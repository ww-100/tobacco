"""Compare full loss graphs, not just duplicated elementary helper functions."""
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from qvpo import QVPOAgent, QVPOConfig
from agent.qvpo import QVPO as OfficialQVPO


@pytest.mark.parametrize('transform',['qadv','qcut','qrelu','qexpn','qcut0n','qcut1n'])
def test_official_actor_loss_gradients_all_weights(transform):
    cfg=QVPOConfig(n_timesteps=3,train_sample=4,chosen=2,batch_size=2,q_transform=transform)
    local=QVPOAgent(4,2,config=cfg)
    space=SimpleNamespace(shape=(2,),low=-np.ones(2,np.float32),high=np.ones(2,np.float32))
    ref=OfficialQVPO(cfg,4,space,None,torch.device('cpu'))
    for key in ('actor','critic'):
        getattr(ref,key).load_state_dict(getattr(local,key).state_dict())
    states=torch.randn(2,4)
    outputs=[]
    for a in (local,ref):
        torch.manual_seed(15)
        result=a._actor_train_loss_graph(states,tuple(a.critic.parameters()),tuple(a.actor.model.parameters()),
                                        1.,a.running_q_mean,a.running_q_std,a._entropy_alpha_tensor)
        result[0].backward()
        outputs.append(result)
    for x,y in zip(*outputs):
        torch.testing.assert_close(x,y,rtol=0,atol=0)
    for x,y in zip(local.actor.parameters(),ref.actor.parameters()):
        torch.testing.assert_close(x.grad,y.grad,rtol=0,atol=0)


def test_entropy_combined_reduction_formula(monkeypatch):
    cfg=QVPOConfig(actor_hidden_dim=16,critic_hidden_dim=16,time_dim=8,
                   n_timesteps=3,train_sample=4,batch_size=2)
    agent=QVPOAgent(4,2,config=cfg)
    captured={}
    def fixed_loss(actions,states,weights):
        # Use actual denoiser predictions with explicit t/epsilon for an independent reduction.
        t=torch.zeros(len(actions),dtype=torch.long)
        noise=torch.ones_like(actions)
        noisy=agent.actor.q_sample(actions,t,noise)
        errors=(agent.actor.model(noisy,t,states)-noise).square()
        captured.update(errors=errors,weights=weights)
        return (errors*weights).mean()
    monkeypatch.setattr(agent.actor,'loss',fixed_loss)
    result=agent._actor_train_loss_graph(torch.randn(2,4),tuple(agent.critic.parameters()),
                                        tuple(agent.actor.model.parameters()),1.,agent.running_q_mean,
                                        agent.running_q_std,agent._entropy_alpha_tensor)[0]
    weighted=captured['errors']*captured['weights']
    expected=(weighted[:2].mean()+10*weighted[2:].mean())/11
    torch.testing.assert_close(result,expected)
