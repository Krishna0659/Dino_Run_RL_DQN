import os
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import CheckpointCallback
from dino_env import LiveChromeDinoEnv

def train_agent():
   
    env = LiveChromeDinoEnv()
    
    
    os.makedirs("./models", exist_ok=True)
    checkpoint_callback = CheckpointCallback(
        save_freq=5000, 
        save_path='./models/',
        name_prefix='dino_dqn'
    )
    
   
    model = DQN(
        "MlpPolicy", 
        env,
        buffer_size=50000,
        learning_starts=1000,
        exploration_fraction=0.2,
        exploration_initial_eps=1.0,  
        exploration_final_eps=0.01,   
        verbose=1
    )
    
    print("Training begins")
    
   
    model.learn(
        total_timesteps=100000, 
        callback=checkpoint_callback,
        log_interval=10
    )
    
    model.save("dino_dqn_final")
    print("Training done , model is saved")
    
    env.close()

if __name__ == "__main__":
    train_agent()