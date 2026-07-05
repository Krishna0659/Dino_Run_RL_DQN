from dino_env import LiveChromeDinoEnv
import time

def test_smart_bot():
    env = LiveChromeDinoEnv()
    
    obs, info = env.reset()
    
    while True:
        speed = obs[0]
        dino_y = obs[1]
        obs_dist = obs[2]
        obs_width = obs[3]
        obs_height = obs[4]
        
        is_jumping = dino_y < 90 
        
        dynamic_jump_threshold = speed * 15.0
        
        if is_jumping:
            action = 0
        elif 0 < obs_dist < dynamic_jump_threshold:
            
            action = 1 
            print(f"JUMP! Speed: {speed:.1f} | Dist: {obs_dist:.1f} | Threshold: {dynamic_jump_threshold:.1f}")
        else:
            action = 0

        obs, reward, terminated, truncated, info = env.step(action)
        
        if terminated:
            print(f"Crashed! Final Score: {info['score']}")
            time.sleep(1)
            obs, info = env.reset()

if __name__ == "__main__":
    test_smart_bot()