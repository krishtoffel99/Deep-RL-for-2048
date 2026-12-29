# Implementation of actor critic algorithm 
import torch
from torch import nn
import numpy as np 
import game_functions as gf

# Actor policy network
class PolicyNetwork(nn.Module): 
    def __init__(self): 
        super().__init__()
        self.flatten = nn.Flatten() 
        # Neural network architecture:
        self.linear_relu_softmax = nn.Sequential(
            nn.Linear(4*4 , 10),
            nn.ReLU(), 
            nn.Linear(10 , 6), 
            nn.ReLU(), 
            nn.Linear(6 , 4), 
            # nn.LogSoftmax(dim = 1)
        )

    # Define a forward pass through the network
    def forward(self , x): 
        # Invoke flatten to convert data array into a vector:
        x = self.flatten(x)
        # Run the input vector through the neural network to compute the outputs (called 'logits')
        logits = self.linear_relu_softmax(x)
        return logits

# Critic value network algorithm 
class ValueNetwork(nn.Module): 
    def __init__(self): 
        super().__init__()
        self.flatten = nn.Flatten() 
        # Neural network architecture:
        self.perceptron = nn.Sequential(
            nn.Linear(4*4 , 10),
            nn.ReLU(), 
            nn.Linear(10 , 6), 
            nn.ReLU(), 
            nn.Linear(6 , 4),
            nn.ReLU(), 
            nn.Linear(4 , 1)
        )

    def forward(self , x): 
        x = self.flatten(x)
        return self.perceptron(x)

# Agent class
class Agent: 
    def __init__(self , policy: PolicyNetwork, value: ValueNetwork, logits, scores, entropy, device):
        self.policy = policy
        self.value = value
        self.device = device
        self.logits = logits # For storing agent's Logits over an episode
        self.scores = scores # For storing agent's value predictions over an episode
        self.entropy = entropy
        self.history = []

    def observation(self): 
        return self.history[-1]
    
    def agent_key_press(self):
        # Obtain observation: 
        state = self.observation()
        # rescale state vector: 
        state_rescaled = state/np.max(state)
        # Load game state into a torch tensor:
        torch_game_state = torch.tensor(np.array([state_rescaled]), dtype = torch.float32, device=self.device)
        # Compute agent's logits: 
        logit = self.policy(torch_game_state)

        # Compute agent's value estimate: 
        val = self.value(torch_game_state)
        self.scores.append(val)
        
        # Sample distribution to obtain action choice
        action_indices = [0 , 1 , 2 , 3 ] 

        # Look over possible actions and determine illegal moves. Set these probabilities to zero to prevent the agent from trying futile moves
        valid_move_mask = torch.ones(logit.shape, dtype = torch.bool)
        action_dict = {0 : ('up', gf.push_up) , 1 : ('down', gf.push_down) , 2 : ('left',gf.push_left) , 3 : ('right', gf.push_right)}
        for n in action_indices: 
            shift_func = action_dict[n][1]
            arr_new = shift_func(state)
            if (arr_new == state).all():
                valid_move_mask[0][n] = False

        # Set value of logits to -inf based on if move is invalid:
        neg_inf = torch.finfo(logit.dtype).min
        masked_logits = torch.where(valid_move_mask , logit , neg_inf)
        probs_tensor = nn.Softmax(dim = 0)(masked_logits[0]).detach().numpy()
        action_choice = np.random.choice(action_indices , p = probs_tensor)

        # Check for probs that are zero, to prevent undefined logs: 
        probs_masked = probs_tensor[probs_tensor > 0]
        # # Computing policy entropy for diagnosis: 
        self.entropy.append(-probs_masked.dot(np.log(probs_masked)))
        # Append logit value to the agent's logits attribute: 
        log_softmax_masked_logits = nn.LogSoftmax(dim = 1)(masked_logits)
        self.logits.append(log_softmax_masked_logits[0][action_choice])
        return action_dict[action_choice][0]