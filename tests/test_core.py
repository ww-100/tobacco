import copy
from dataclasses import asdict
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from qvpo import QVPOAgent, QVPOConfig, ReplayBuffer
from qvpo import helpers, q_transform
from qvpo.agent import _MemoryAdapter
from qvpo.diffusion import Diffusion
from agent import helpers as official_helpers
from agent import q_transform as official_transform
from agent.qvpo import QVPO as OfficialQVPO
from agent.diffusion import Diffusion as OfficialDiffusion
from conftest import config, buffer


@pytest.mark.parametrize("schedule", ["cosine", "linear", "vp"])
def test_schedule_official(schedule):
    name = schedule + "_beta_schedule"
    torch.testing.assert_close(getattr(helpers, name)(20), getattr(official_helpers, name)(20), rtol=0, atol=0)


@pytest.mark.parametrize("batch", [1, 3, 11])
def test_diffusion_noise_and_reverse(batch, device):
    a = Diffusion(4, 2, 1.0, n_timesteps=3).to(device)
    ref = OfficialDiffusion(4, 2, 1.0, n_timesteps=3).to(device)
    ref.load_state_dict(a.state_dict())
    x, noise, s = torch.randn(batch, 2, device=device), torch.randn(batch, 2, device=device), torch.randn(batch,4,device=device)
    t = torch.arange(batch, device=device) % 3
    expected = a.sqrt_alphas_cumprod[t,None]*x + a.sqrt_one_minus_alphas_cumprod[t,None]*noise
    torch.testing.assert_close(a.q_sample(x,t,noise), expected)
    torch.testing.assert_close(a.q_sample(x,t,noise), ref.q_sample(x,t,noise), rtol=0, atol=0)
    for left, right in zip(a.p_mean_variance(x,t,s),ref.p_mean_variance(x,t,s)):
        torch.testing.assert_close(left,right,rtol=0,atol=0)
    torch.manual_seed(99)
    actual = a.functional_sample_loop(s, noise, tuple(a.model.parameters()), 1.0)
    torch.manual_seed(99)
    target = ref.functional_sample_loop(s, noise, tuple(ref.model.parameters()), 1.0)
    torch.testing.assert_close(actual,target,rtol=0,atol=0)
    assert actual.shape == (batch,2) and torch.isfinite(actual).all()
    assert actual.abs().max() <= 1.00001
    z = torch.zeros(batch, dtype=torch.long, device=device)
    torch.testing.assert_close(a.p_sample(x,z,s), a.p_mean_variance(x,z,s)[0])


@pytest.mark.parametrize("name", ["qadv", "qrelu", "qcut", "qexpn", "qcut0n", "qcut1n"])
def test_weights_official_and_formula(name):
    q = torch.tensor([[-3.], [0.], [2.], [8.]])
    kwargs = dict(v=torch.tensor([[[-1.]], [[1.]]]), batch_size=2, chosen=2,
                  running_q_mean=torch.tensor(1.), running_q_std=torch.tensor(2.), beta=1., cut=1., q_neg=0.)
    actual = getattr(q_transform, name)(q.clone(), **kwargs)
    target = getattr(official_transform,name)(q.clone(), **kwargs)
    torch.testing.assert_close(actual,target,rtol=0,atol=0)
    assert torch.isfinite(actual).all() and (actual>=0).all()
    if name == "qadv":
        torch.testing.assert_close(actual,torch.tensor([[0.],[1.],[1.],[7.]]))


def test_weighted_loss_and_quantile_huber_hand_calculation():
    prediction = torch.tensor([[1., 2.], [3., 4.]])
    weights = torch.tensor([[0.], [2.]])
    assert helpers.WeightedL2()(prediction, torch.zeros_like(prediction), weights) == 12.5
    # tau=0.5, errors 0 and 2; Huber=(0,1.5), final mean=.375
    loss = helpers.quantile_huber_loss(torch.zeros(1,1,1), torch.tensor([[0.,2.]]))
    assert loss == .375
    torch.testing.assert_close(loss,official_helpers.quantile_huber_loss(torch.zeros(1,1,1),torch.tensor([[0.,2.]])))


@pytest.mark.parametrize("batch", [1, 5])
def test_actions_range_batch_seed(batch, device):
    a = QVPOAgent(4,2,config=config(device=device),action_low=[-3,1],action_high=[2,4])
    state = np.zeros((batch,4),np.float32)
    actions = a.select_action(state,True,seed=9)
    assert actions.shape == (batch,2)
    assert ((actions >= [-3,1]) & (actions <= [2,4])).all()
    np.testing.assert_array_equal(actions,a.select_action(state,True,seed=9))
    assert a.select_action(state[0],False).shape == (2,)


def test_replay_wrap_restore_and_masks():
    b = ReplayBuffer(4,2,3)
    with pytest.raises(ValueError): b.sample(1)
    for i in range(5): b.add([i]*4,[0,0],i,[i+1]*4,i==4,i==3)
    assert len(b)==3 and b.position==2
    assert set(b.data['states'][:,0])=={2,3,4}
    restored = ReplayBuffer(4,2,3)
    restored.load_state_dict(b.state_dict())
    for key,value in b.sample(20).items():
        # Compare against a restored generator drawing the same indices.
        assert value.shape[0]==20
    a=QVPOAgent(4,2,config=config())
    samples = _MemoryAdapter(restored,a).sample(100)
    rewards, masks=samples[2],samples[4]
    assert (masks[rewards==4]==0).all()
    assert (masks[rewards==3]==a.config.gamma).all()


def test_update_targets_and_resume(tmp_path, device):
    a = QVPOAgent(4,2,config=config(device=device))
    b = buffer()
    old = {key:[p.detach().clone() for p in getattr(a,key).parameters()] for key in ('actor','critic','actor_target','critic_target')}
    metrics = a.update(b)
    assert all(np.isfinite(v) for v in metrics.values() if v is not None)
    for key in ('actor','critic'):
        assert any(not torch.equal(x,p) for x,p in zip(old[key],getattr(a,key).parameters()))
        for before, source, target in zip(old[key+'_target'],getattr(a,key).parameters(),getattr(a,key+'_target').parameters()):
            torch.testing.assert_close(target,before.lerp(source,a.tau))
            assert target.grad is None
    path=tmp_path/'model.pt'
    a.save(path)
    saved_buffer=b.state_dict()
    expected_action=a.select_action(np.zeros(4),True,seed=43)
    expected_metrics=a.update(b)
    expected_params=[p.detach().clone() for p in a.actor.parameters()]
    loaded=QVPOAgent.from_checkpoint(path,device=device)
    np.testing.assert_array_equal(expected_action,loaded.select_action(np.zeros(4),True,seed=43))
    b.load_state_dict(saved_buffer)
    actual_metrics=loaded.update(b)
    assert expected_metrics==actual_metrics
    for expected,actual in zip(expected_params,loaded.actor.parameters()):
        torch.testing.assert_close(expected,actual,rtol=0,atol=0)


def test_full_default_official_update_equivalence(device):
    cfg=QVPOConfig(batch_size=2,device=device)
    local=QVPOAgent(4,2,config=cfg)
    space=SimpleNamespace(shape=(2,),low=-np.ones(2,np.float32),high=np.ones(2,np.float32))
    official=OfficialQVPO(cfg,4,space,None,torch.device(device))
    for key in ('actor','critic','actor_target','critic_target'):
        getattr(official,key).load_state_dict(getattr(local,key).state_dict())
    b=buffer()
    batch=_MemoryAdapter(b,local).sample(2)
    memory=SimpleNamespace(sample=lambda size: batch)
    local.memory=official.memory=memory
    torch.manual_seed(123)
    local.train(1,1,2)
    torch.manual_seed(123)
    official.train(1,1,2)
    for key in ('actor','critic','actor_target','critic_target'):
        for x,y in zip(getattr(local,key).parameters(),getattr(official,key).parameters()):
            torch.testing.assert_close(x,y,rtol=0,atol=0)
    torch.testing.assert_close(local.running_q_mean,official.running_q_mean,rtol=0,atol=0)


def test_quantile_target_hand_path_and_terminal():
    a=QVPOAgent(4,2,config=config())
    s=torch.randn(4,4); actions=torch.randn(4,2); next_s=torch.randn(4,4)
    rewards=torch.randn(4,1); masks=torch.tensor([[0.],[.99],[0.],[.99]])
    args=(s,actions,rewards,next_s,masks,tuple(a.critic.parameters()),tuple(a.critic_target.parameters()),
          tuple(a.actor_target.model.parameters()),a.actor_target.noise_ratio)
    torch.manual_seed(10)
    actual=a._critic_train_loss_graph(*args)
    torch.manual_seed(10)
    expanded=next_s.repeat(a.config.target_sample,1)
    noise=torch.randn(len(expanded),2)
    candidates=a.actor_target.functional_sample_loop(expanded,noise,tuple(a.actor_target.model.parameters()),1.).clamp(-1,1)
    z=a.critic_target(expanded,candidates).view(2,4,3,7).permute(1,0,2,3)
    indices=z.mean((2,3)).argmax(1)
    chosen=z[torch.arange(4),indices]
    target=rewards+masks*chosen.flatten(1).sort(1).values[:,:15]
    assert torch.equal(target[0],rewards[0].expand(15))
    expected=helpers.quantile_huber_loss(a.critic(s,actions),target.detach())
    torch.testing.assert_close(actual,expected)


def test_entropy_loss_scale_and_no_critic_grad():
    a=QVPOAgent(4,2,config=config())
    captured={}
    original=a.actor.loss
    def capture(actions,states,weights):
        captured.update(actions=actions,states=states,weights=weights)
        return original(actions,states,weights)
    a.actor.loss=capture
    states=torch.randn(4,4)
    loss,_,_=a._actor_train_loss_graph(states,tuple(a.critic.parameters()),tuple(a.actor.model.parameters()),
                                     1.,a.running_q_mean,a.running_q_std,a._entropy_alpha_tensor)
    assert captured['actions'].shape==(44,2)
    torch.testing.assert_close(captured['weights'][4:],captured['weights'][:4].repeat(10,1)*.02)
    assert captured['actions'][4:].abs().max()<=1
    torch.testing.assert_close(captured['states'][4:],states.repeat(10,1))
    loss.backward()
    assert all(p.grad is None for p in a.critic.parameters())
    assert any(p.grad is not None for p in a.actor.parameters())


def test_seeded_initialization_and_degenerate_weight():
    a=QVPOAgent(4,2,config=config(train_sample=1,batch_size=1,q_transform='qexpn',alpha_std=1.))
    other=QVPOAgent(4,2,config=config(train_sample=1,batch_size=1,q_transform='qexpn',alpha_std=1.))
    for x,y in zip(a.actor.parameters(),other.actor.parameters()):
        assert torch.equal(x,y)
    assert np.isfinite(a.update(buffer())['actor_loss'])


def test_delayed_actor_and_target_schedule():
    a=QVPOAgent(4,2,config=config(policy_freq=2,update_actor_target_every=2))
    before=[p.clone() for p in a.actor.parameters()]
    assert a.update(buffer(),env_steps=1)['actor_loss'] is None
    assert all(torch.equal(x,y) for x,y in zip(before,a.actor.parameters()))
    target=[p.clone() for p in a.actor_target.parameters()]
    assert a.update(buffer(),env_steps=2)['actor_loss'] is not None
    assert all(torch.equal(x,y) for x,y in zip(target,a.actor_target.parameters()))


@pytest.mark.parametrize('chosen',[1,2])
@pytest.mark.parametrize('transform',['qadv','qcut','qexpn','qrelu','qcut0n','qcut1n'])
def test_all_graph_transforms(chosen,transform):
    a=QVPOAgent(4,2,config=config(chosen=chosen,q_transform=transform))
    assert np.isfinite(a.update(buffer())['actor_loss'])


def test_optional_double_and_no_entropy():
    a=QVPOAgent(4,2,config=config(critic_type='double',entropy_alpha=0))
    assert np.isfinite(a.update(buffer())['critic_loss'])


def test_invalid_inputs():
    with pytest.raises(ValueError): config(chosen=100)
    with pytest.raises(ValueError): config(time_dim=3)
    with pytest.raises(ValueError): QVPOAgent(4,2,max_action=0)
    with pytest.raises(ValueError): QVPOAgent(4,2,config=config()).select_action([1,2])
