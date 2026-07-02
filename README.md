# CoF Boss DRQN Fixed Core Files

이 파일 세트는 다음 오류를 기준으로 정리된 교체본입니다.

- `obs_dim mismatch: got 44, expected 50`
- `BossConfig object has no attribute player_dodge_chance`

## 교체 대상

프로젝트 루트 `CoF_Boss_DRQN` 안에서 같은 경로에 덮어씌우세요.

```text
configs/boss_config.py
envs/cof_boss_env.py
models/drqn.py
agents/replay_buffer.py
trainer/train.py
trainer/evaluate.py
tools/check_env_config.py
tools/smoke_test_env.py
```

## 먼저 검사

```powershell
python tools/check_env_config.py
python tools/smoke_test_env.py
```

## 학습

```powershell
python -m trainer.train --episodes 3000 --run-name cof_boss_v1_fixed
```

## 평가

```powershell
python -m trainer.evaluate --checkpoint runs/cof_boss_v1_fixed/models/best.pt --episodes 20
```
