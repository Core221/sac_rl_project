#!/bin/sh

#reset_mode:  #0=random, 1=interval  2=performance
#optimizer_mode: #0=ohne, 1=critics, 2=actor, 3=beide(actor+critics)

#    policy_lr: float = 3e-4
#    q_lr: float = 3e-4

seed_max=10


# PC1 (Curie Schnell)
#python clean_sac_cont.py --seed 1 --reset_mode 2 --optimizer_mode 3 --perf_window 4 --env_id "Ant-v5" --total_timesteps 1500000 --interval_steps 42
#python clean_sac_cont.py --seed 2 --reset_mode 2 --optimizer_mode 3 --perf_window 4 --env_id "Ant-v5" --total_timesteps 1500000 --interval_steps 42
#python clean_sac_cont.py --seed 5 --reset_mode 2 --optimizer_mode 3 --perf_window 4 --env_id "Ant-v5" --total_timesteps 1500000 --interval_steps 42


# PC2 (Stauss Schnell)
#python clean_sac_cont.py --seed 3 --reset_mode 2 --optimizer_mode 3 --perf_window 4 --env_id "Ant-v5" --total_timesteps 1500000 --interval_steps 42
#python clean_sac_cont.py --seed 11 --reset_mode 2 --optimizer_mode 3 --perf_window 4 --env_id "Ant-v5" --total_timesteps 1500000 --interval_steps 42
#python clean_sac_cont.py --seed 6 --reset_mode 2 --optimizer_mode 3 --perf_window 4 --env_id "Ant-v5" --total_timesteps 1500000 --interval_steps 42


# PC4 (Lennart)
#python clean_sac_cont.py --seed 5 --reset_mode 2 --optimizer_mode 3 --perf_window 4 --env_id "Ant-v5" --total_timesteps 1500000 --interval_steps 42
#python clean_sac_cont.py --seed 6 --reset_mode 2 --optimizer_mode 3 --perf_window 4 --env_id "Ant-v5" --total_timesteps 1500000 --interval_steps 42

# PC5 (Helm Langsam)
#python clean_sac_cont.py --seed 7 --reset_mode 2 --optimizer_mode 3 --perf_window 4 --env_id "Ant-v5" --total_timesteps 1500000 --interval_steps 42
#python clean_sac_cont.py --seed 8 --reset_mode 2 --optimizer_mode 3 --perf_window 4 --env_id "Ant-v5" --total_timesteps 1500000 --interval_steps 42

# PC3 (Saale Langsam)
python clean_sac_cont.py --seed 9 --reset_mode 2 --optimizer_mode 3 --perf_window 4 --env_id "Ant-v5" --total_timesteps 1500000 --interval_steps 42
python clean_sac_cont.py --seed 10 --reset_mode 2 --optimizer_mode 3 --perf_window 4 --env_id "Ant-v5" --total_timesteps 1500000 --interval_steps 42
