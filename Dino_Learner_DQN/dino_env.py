import gymnasium as gym
from gymnasium import spaces
import numpy as np
import time
from playwright.sync_api import sync_playwright

class LiveChromeDinoEnv(gym.Env):
    def __init__(self, port=9222):
        super(LiveChromeDinoEnv, self).__init__()
        
        # 0 = Run, 1 = Jump, 2 = Duck 
        self.action_space = spaces.Discrete(3)
        
        self.observation_space = spaces.Box(
            low=-2000.0, high=2000.0, shape=(6,), dtype=np.float32
        )
        
        self.frame_skip = 3 
        
        self.playwright = sync_playwright().start()
        try:
            self.browser = self.playwright.chromium.connect_over_cdp(f"http://localhost:{port}")
        except Exception:
            raise RuntimeError(f"Could not connect to Chrome on port {port}.")
            
        self.page = None
        for context in self.browser.contexts:
            for page in context.pages:
                if "dino" in page.url.lower() or "dino" in page.title().lower():
                    self.page = page
                    break
            if self.page: break
            
        if not self.page:
            self.page = self.browser.contexts[0].pages[0]
            
        self.page.bring_to_front()
        print(f"Scanning structure for Dino engine on tab: {self.page.title()}...")
        
        self.game_context = None
        check_js = """
            () => {
                if (typeof Runner !== 'undefined') {
                    if (!Runner.instance_) {
                        try { new Runner('.interstitial-wrapper'); } catch(e) {}
                    }
                    return Runner.instance_ != null;
                }
                return false;
            }
        """
        
        for attempt in range(5):
            try:
                if self.page.evaluate(check_js):
                    self.game_context = self.page
                    break
            except: pass
            
            if not self.game_context:
                for frame in self.page.frames:
                    try:
                        if frame.evaluate(check_js):
                            self.game_context = frame
                            break
                    except: pass
            if self.game_context: break
            time.sleep(0.5)
            
        if not self.game_context:
             raise RuntimeError("Could not find 'Runner.instance_'.")
             
        self.current_key = None
        self.last_state = None
        print("Successfully hooked Physics-Accurate RL Environment!")


    def _apply_action(self, action):
        if action == 0: 
            if self.current_key:
                self.page.keyboard.up(self.current_key)
                self.current_key = None
        elif action == 1: 
            if self.current_key == "ArrowDown":
                self.page.keyboard.up("ArrowDown")
            self.page.keyboard.press("Space")
            self.current_key = "Space"
        elif action == 2: 
            if self.current_key == "Space":
                self.page.keyboard.up("Space")
            self.page.keyboard.down("ArrowDown") 
            self.current_key = "ArrowDown"


    def _wait_for_frames(self):
        
        js_code = f"""
        () => {{
            return new Promise((resolve) => {{
                const inst = Runner.instance_;
                let framesWaited = 0;
                
                const checkState = () => {{
                    framesWaited++;
                    
                    
                    if (inst.crashed || framesWaited >= {self.frame_skip}) {{
                        let speed = inst.currentSpeed;
                        let dinoY = inst.tRex.yPos;
                        
                       
                        let dinoVy = inst.tRex.jumpVelocity || 0; 
                        
                        let obsDist = 800; let obsW = 0; let obsH = 0;
                        if (inst.horizon && inst.horizon.obstacles && inst.horizon.obstacles.length > 0) {{
                            let obs = inst.horizon.obstacles[0];
                            obsDist = obs.xPos - inst.tRex.xPos; 
                            
                            
                            if (obsDist < 0 && inst.horizon.obstacles.length > 1) {{
                                obs = inst.horizon.obstacles[1];
                                obsDist = obs.xPos - inst.tRex.xPos;
                            }}
                            
                            if (obsDist >= 0) {{
                                obsW = obs.width; 
                                obsH = obs.typeConfig.height; 
                            }} else {{
                                obsDist = 800; 
                            }}
                        }}
                        
                        let true_score = Math.floor((inst.distanceRan || 0) * 0.025);
                        
                        resolve({{
                            state: [speed, dinoY, dinoVy, obsDist, obsW, obsH],
                            crashed: inst.crashed,
                            score: true_score
                        }});
                    }} else {{
                        requestAnimationFrame(checkState);
                    }}
                }};
                checkState();
            }});
        }}
        """
        result = self.game_context.evaluate(js_code)
        
        state = np.array(result["state"], dtype=np.float32)
        return state, result["crashed"], result["score"]


    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._apply_action(0) 
        
        js_status = "() => Runner.instance_ ? {crashed: Runner.instance_.crashed, playing: Runner.instance_.playing} : {crashed: false, playing: false}"
        status = self.game_context.evaluate(js_status)
        
        if status.get("crashed"):
            self.game_context.evaluate("Runner.instance_.restart()")
            time.sleep(0.1) 
        elif not status.get("playing"):
            self.page.keyboard.press("Space")
            time.sleep(0.1)
            
        state, _, score = self._wait_for_frames()
        self.last_state = state 
        return state, {"score": score}


    def step(self, action):
        
        obs_dist = self.last_state[3]
        
        
        if obs_dist > 100:
            action = 0
            
        self._apply_action(action)
        
        state, is_crashed, score = self._wait_for_frames()
        self.last_state = state 
        
        
        if not is_crashed:
            reward = 0.1 
            terminated = False
        else:
            reward = -10.0
            terminated = True
            
        return state, reward, terminated, False, {"score": score}


    def close(self):
        self.browser.close()
        self.playwright.stop()