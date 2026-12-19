# Forward-Forward 알고리즘 연구

[English](README.md) · **한국어** &nbsp; | &nbsp; 세종대학교 · 2023년 하계 창의학기제

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-C24129?style=flat&logo=pytorch&logoColor=white) ![CUDA](https://img.shields.io/badge/CUDA-527A10?style=flat&logo=nvidia&logoColor=white)

손글씨 숫자 하나를 분류할 때, 후보 숫자 10개의 점수를 구하려면 같은 이미지를 열 번 처리해야 할까요? 저희 팀은 PyTorch와 MNIST로 이 질문을 실험했습니다. [이미지와 레이블의 연산을 분리한 모델](separated-forward/FF2_seperate_model.py)은 이미지 특징을 한 번만 계산한 뒤 각 후보 레이블의 표현과 결합합니다.

> **2026년 12월 20일에 복원한 연구 기록입니다.** 팀이 공유한 Google Drive에서 소스와 실험 기록을 내려받았습니다. 원본에는 Git 이력이 없어 파일 수정 시각을 기준으로 2023년 6월 26일~7월 19일에 해당하는 커밋 8개를 구성했습니다. 커밋 메시지와 디렉터리 구조, 문서는 복원 과정에서 새로 만들었습니다.

[실험 방법(영문)](docs/methodology.md) · [실험 결과(영문)](docs/results.md) · [파일 목록(영문)](docs/inventory.md) · [연구 회고](https://nyongcho.github.io/posts/ff-algorithm-machine-learning-ml-backprop/)

## 실험별 코드

| 파일 수정일 | 디렉터리 | 내용 |
| --- | --- | --- |
| 6월 26일 | [baseline](baseline/) | MNIST 분류를 위한 역전파 모델과 Forward-Forward 모델 |
| 6월 27일 | [layer-analysis](layer-analysis/) | 층별 적합도(goodness) 점수 분석과 공용 MNIST 데이터 로더 |
| 6월 28~29일 | [baseline/ff-carlo](baseline/ff-carlo/) | 또 다른 Forward-Forward 구현과 비교 실험 스크립트 |
| 7월 1일 | [separated-forward](separated-forward/) | 학습과 예측에서 이미지와 레이블의 연산 경로를 분리한 모델 |
| 7월 5일 | [gan-experiments](gan-experiments/) | 일반 GAN과 판별기에 Forward-Forward를 적용한 GAN |
| 7월 18~19일 | [ood-detection](ood-detection/) | 학습 데이터의 분포를 벗어난 입력을 탐지하는 후속 실험 |

Python 파일 22개를 원본과 바이트 단위로 동일하게 보존했습니다. 파일명에 쓰인 `seperate` 등의 철자도 그대로 두었습니다. [실행 환경 안내(영문)](docs/methodology.md#running-the-archived-code)에서 MNIST 데이터 로더, CUDA 요구 사항, 누락된 분포 외 탐지 모듈을 확인할 수 있습니다. 당시 실행 환경은 남아 있지 않아 복원 과정에서 실험을 다시 실행하지 않았습니다.

## Git 이력을 구성한 방법

- 파일 수정일별로 커밋을 하나씩 만들었습니다. 각 날짜의 마지막 수정 시각을 초 단위로 작성 시각과 커밋 시각에 모두 적용했습니다. 복원 문서는 실제 작성일에 커밋했습니다.
- **13개 파일**에는 NTFS의 마지막 기록 시각이 남아 있어 UTC에서 한국 표준시(KST, UTC+09:00)로 변환했습니다.
- **9개 파일**은 `FF-carlo.zip`과 `ff-ood/`에 ZIP 시각만 남아 있었습니다. 원래 시간대를 확인할 수 없어 기록된 시각을 그대로 한국 표준시로 해석했습니다.
- 팀 보고서에는 6월 22일부터 실험 기록이 있습니다. 커밋 날짜는 남아 있는 소스의 수정 시각만으로 정했고, 중간 버전은 추정해서 추가하지 않았습니다.
- Git에 표시되는 작성자는 복원 작업을 맡은 사람입니다. 팀원들이 코드를 공유하고 외부 구현도 참고했기 때문에 파일 수정 시각만으로 개인별 기여나 실제 실험 시점을 확정할 수 없습니다.

[파일 목록](docs/inventory.md)에서 각 파일의 출처를 확인할 수 있습니다. 저장소 최상위 디렉터리에서 `sha256sum -c docs/SHA256SUMS`를 실행하면 원본과 일치하는지 검증할 수 있습니다. 개인 보고서, 행정 자료, 데이터셋, 체크포인트와 생성 결과물은 제외했습니다.

## 참고 자료와 출처

- Geoffrey Hinton의 논문 [The Forward-Forward Algorithm: Some Preliminary Investigations](https://arxiv.org/abs/2212.13345).
- [baseline/FF2.py](baseline/FF2.py)에는 [Mohammad Pezeshki의 구현](https://github.com/mohammadpz/pytorch_forward_forward)과 Vivek V Patel의 수정 사항이 명시돼 있습니다. 원본의 출처 주석도 보존했습니다.
- 팀 참고 자료에는 [PyTorch의 MNIST 예제](https://github.com/pytorch/examples/tree/main/mnist_forward_forward)와 [Carlo Alberto Barbano의 구현](https://github.com/carloalbertobarbano/forward-forward-pytorch)이 포함돼 있습니다.

팀과 외부 개발자가 작성한 코드에 일괄적으로 적용하는 라이선스는 없습니다. 재배포 전에 각 원본의 이용 조건과 저작권 표시를 확인해 주세요.
