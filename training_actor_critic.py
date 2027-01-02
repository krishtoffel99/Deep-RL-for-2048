from game_agent_friendly import generate
import torch
import numpy as np
import torch.optim as optim

# Accessing model library: 
import sys 
from pathlib import Path 
model_dir = Path(__file__).resolve().parent.parent / "models"
sys.path.append(str(model_dir))

# -------------------------
# MODELS
# -------------------------

from models import v2 as model

# Get GPU device if available:
device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
print(f"Using {device} device")

# Initialise policy network (Actor)
policy_model = model.PolicyNetwork().to(device)

# Initialise valude network (Critic)
value_model = model.ValueNetwork().to(device)

# ------------------------------
# LOSSES
# ------------------------------

# Critic temporal difference error: 
def td_error(rewards ,agent , gamma):
    '''
    Computes the TD error at every step of the game to feed into the critic loss and the actor loss. This is returned as a vector.
    '''

    rewards_vector = torch.tensor(rewards , dtype = torch.float32, device = device)

    scores_vector = torch.cat(agent.scores , dim = 0).squeeze(-1)
    # We detach the values of the next-state scores so that gradients do not flow through the target also. This is because TD(0) is a semigradient method.
    next_scores = torch.cat([scores_vector[1:], scores_vector.new_zeros(1)]).detach()
    # TD error vector: 
    td_error_vector = rewards_vector + gamma*next_scores - scores_vector

    return td_error_vector

def critic_loss(rewards , agent, gamma):
    '''
    Critic loss- squared error between the prediction and target
    '''
    td_vec = td_error(rewards , agent , gamma)
    return td_vec.pow(2).mean()

def actor_loss(rewards , agent , gamma): 
    '''
    Actor loss- REINFORCE loss with returns substituted for TD errors.
    '''
    td_vec = td_error(rewards , agent , gamma).detach()
    logits_tensor = torch.stack(agent.logits)
    return -td_vec.dot(logits_tensor)
# ------------------------------------------
# DIAGNOSTIC FUNCTIONS
# ------------------------------------------
def compute_grad_norm(model):
    total_norm_sq = 0.0 
    for p in model.parameters(): 
        if p.grad is not None: 
            param_norm = p.grad.data.norm(2)
            total_norm_sq += param_norm.item()**2
    return total_norm_sq**0.5

def G_t(t, rewards, gamma): 
    '''
    Computes return in state at time t
    '''
    d = np.array([gamma**i for i in range(len(rewards) - t)])
    r = rewards[t:]
    return d@r

# --------------------------------
# TRAINING
# --------------------------------

from dataclasses import dataclass , asdict

@dataclass 
class Config: 
    NUM_EPISODES : int
    LEARNING_RATE_CRITIC : float 
    LEARNING_RATE_ACTOR : float
    GAMMA : float 
    SEED : int

config = Config(NUM_EPISODES=20000 , LEARNING_RATE_CRITIC= 1e-3, LEARNING_RATE_ACTOR= 1e-3, GAMMA=0.99 , SEED=None)

optimiser_actor = optim.Adam(policy_model.parameters(), lr = config.LEARNING_RATE_ACTOR, weight_decay=1e-5)

optimiser_critic = optim.Adam(value_model.parameters(), lr = config.LEARNING_RATE_CRITIC, weight_decay=1e-5)

# Initialising tensorboard writer: 
import lab_diary_functions as ldf 

run_directory , writer = ldf.log_run(config , "runs/actor_critic")


# Initialise start state of the game:
state_0 = np.array([[0 , 0 , 0 , 0] , [0 , 2 , 0 , 0] , [0 , 0 , 2 , 0 ] , [0 , 0 ,0 , 0]])

for n in range(config.NUM_EPISODES): 
    print('RUNNING EPISODE: ', n)
    optimiser_actor.zero_grad() 
    optimiser_actor.zero_grad()

    agent = model.Agent(policy_model, value_model, [], [],[], device)

    # Generate an episode to train: 
    states, actions, rewards = generate(state_0 , agent, seed = config.SEED)

    # Compute losses: 
    l_critic = critic_loss(rewards , agent , config.GAMMA)
    l_actor = actor_loss(rewards , agent , config.GAMMA)
    
    # Compute gradients: 
    l_critic.backward() 
    l_actor.backward() 

    # Compute deviation from value estimates (scores) and actual returns:
    returns = [G_t(t , rewards, config.GAMMA) for t in range(len(rewards))]
    scores_arr = np.array([v.detach().numpy() for v in agent.scores]).flatten()
    value_return_mse = np.mean(returns - scores_arr)
    
    # Logging stuff: 
    writer.add_scalar("losses/critic_loss", l_critic , n)
    writer.add_scalar("losses/MSE_value_v_true-return", value_return_mse, n)
    writer.add_scalar("losses/actor_loss", l_actor , n)
    writer.add_scalar("reward/episode_maxtile" , np.max(states[-1]), n)
    writer.add_scalar("reward/episode_initial_return" , returns[0], n)
    writer.add_scalar("reward/episode_rewards" , sum(rewards) , n)
    writer.add_scalar("episode/episode_lengths" , len(states) , n)
    writer.add_scalar("diagnostics/grad_norm" , compute_grad_norm(policy_model) , n)
    writer.add_scalar("diagnostics/policy_entropy" , np.mean(agent.entropy), n)
    
    # Implement optimisation step: 
    optimiser_critic.step()
    optimiser_actor.step() 

writer.close() 





    
