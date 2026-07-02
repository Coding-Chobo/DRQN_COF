# CoF Boss DRQN v1_roles

이 교체본은 v0_simple_env에서 얻은 결과를 기준선으로 두고, 플레이어 3명을 Terra / Gideon / Kallari 역할로 분리한 버전이다.

## 핵심 변경점

- `obs_dim`: 44 -> 59
- `action_dim`: 11 유지
- 보스 모델 구조: DRQN 유지
- 기본 hidden_dim: 64 -> 128
- Player 0 = Terra: 탱커 / 근접 압박
- Player 1 = Gideon: 원거리 / 광역 압박
- Player 2 = Kallari: 암살자 / 고기동
- 플레이어별 HP, 선호 거리, 공격 사거리, 공격 확률, 회피 확률, 이동기 쿨타임 추가
- DRQN epsilon 랜덤 행동 중에도 GRU hidden state가 갱신되도록 `trainer/train.py` 수정
- `tools/analyze_policy.py` 추가: 모델/랜덤 정책의 행동 분포와 타겟 분포 분석

## 아직 넣지 않은 것

- Terra/Gideon/Kallari의 모든 스킬 풀 구현
- 보호막, 무적, 디버프, 궁극기 전체 구현
- 실제 Unreal 충돌/애니메이션/서버 동기화
- ONNX 변환

이 버전은 최종 AI가 아니라 `v1_roles` 검증 단계다.

## 실행 순서

```powershell
python tools/check_env_config.py
python tools/smoke_test_env.py
python -m trainer.train --episodes 30 --run-name test_v1_roles_30
python -m trainer.train --episodes 300 --run-name test_v1_roles_300
python -m trainer.evaluate --checkpoint .\runs\test_v1_roles_300\models\best.pt --episodes 100 --out .\runs\test_v1_roles_300\logs\eval_best_100.json
python tools/analyze_policy.py --checkpoint .\runs\test_v1_roles_300\models\best.pt --episodes 100 --mode both --out .\runs\test_v1_roles_300\logs\policy_analysis_best_100.json
```

## 판단 기준

v1_roles는 v0보다 전투가 길어지는 것이 정상이다.

권장 목표:

- `win_rate`: 80~95% 근처
- `steps_mean`: 80~150 이상
- `boss_death_rate`: 0~10% 정도
- 특정 행동 하나가 70% 이상이면 보상/쿨타임/행동 조건 수정 필요
- random baseline이 너무 높으면 환경이 여전히 쉬운 것

## 다음 버전 방향

- v2_core_skills: TerraDash / Gideon WaterCannon / Kallari Teleport 또는 Backflip을 대표 스킬로 추가
- v3_status_effects: Terra 보호막, Gideon 디버프, Kallari 무적 상태 추가
- v4_ultimates: 궁극기/강한 스킬 추가
- v5_unreal_spec: Unreal observation/action 순서 고정 후 최종 학습 및 ONNX 변환
