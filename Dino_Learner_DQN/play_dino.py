from stable_baselines3 import DQN
from dino_env import LiveChromeDinoEnv
import time

def watch_ai_play():
    print("Initializing environment...")
    env = LiveChromeDinoEnv()

    model = DQN.load(r"C:\Users\gaur5\OneDrive\Documents\Dino_Learner\dino_dqn_final")
    
    print(" AI gameplay starting now...")
    obs, info = env.reset()
    
    while True:
        action, _states = model.predict(obs, deterministic=True)
        
        obs, reward, terminated, truncated, info = env.step(int(action))
        
        if terminated:
            print(f"Game Over | Score: {info['score']}")
            time.sleep(1)
            obs, info = env.reset()

if __name__ == "__main__":
    watch_ai_play()