# 여울 Studio 52 · 한 장에서 Live2D까지

일러스트를 넣으면 원화의 파츠와 깊이를 나누고, 얼굴과 몸, 머리카락과 의상에 움직임을 붙여 VTube Studio에서 열 수 있는 모델을 만든다. 먼저 사용 목적에 맞는 경로를 고른다.

## 전달받은 모델을 바로 열려면

메일에서 Cargo, Rose, Lace 중 한 개의 ZIP을 받아 압축을 푼다. `AutoAvatar.model3.json`이 든 폴더 전체를 VTube Studio의 `Live2DModels` 폴더에 넣고 모델 목록을 새로 연다. 모델 파일 하나만 이동하면 텍스처나 물리 파일을 불러올 수 없다. [모델 불러오기](https://github.com/DenchiSoft/VTubeStudio/wiki/Loading-your-own-Models)

## RTX 5080에서 새로 만들려면

Windows x64에 NVIDIA 드라이버, Git, Node.js 22와 uv를 설치한 후 PowerShell을 연다. [설치 가이드와 오류별 대처](docs/RTX-5080.md)를 먼저 읽는다.

```powershell
git clone https://github.com/lesser-neoguri/yeoul-live2d.git
Set-Location yeoul-live2d
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\tools\setup-5080.ps1
.\Yeoul5080.cmd
```

제작 화면에서 `art/yeoul.png`를 불러온다. 첫 실행은 1024px에 장식 복원과 AI 재생성을 끈다. 기본 가중치 다운로드에는 인터넷이 필요하며 추론은 로컬 GPU 0에서 진행된다. 추가 생성 모델은 [선택 기능](docs/LOCAL-AUTOMATION.md)을 참고한다.

## 비교 영상에서 확인할 곳

| 시간 | 모델 | 확인할 차이 |
| --- | --- | --- |
| 0~7초 | 06 Cargo | 팔이 벌어질 때 멜빵의 색과 소매 뒤로 돌아가는 끝단 |
| 7~14초 | 08 Rose | 가늘게 뻗은 분홍 머리끝의 색과 연결 |
| 14~21초 | 10 Lace | 고개가 돌아가도 양쪽 리본 끈이 소매를 따라가는지 |

08은 머리핀, 목걸이와 손의 소품을 잘못 제안했다. 두 번 모두 원화와 맞는 후보가 없었고 별도 분류기에서도 장식 근거가 약해 원본을 유지했다. 비교 영상과 원화 기반 예시는 메일 수신자에게 별도 공유한다.

## 어디까지 검증했나

- 51차의 세 모델에서 총 630프레임을 확인했다. 화면 경계 접촉과 기준을 넘는 목 아래 분리 조각은 0건이었다. 내부의 미세한 색 차이와 겹침은 눈으로 확인해야 한다.
- 52차는 파츠 분리와 깊이 계산을 별도 프로세스에 나눴다. 개발 PC에서 PyTorch 할당 한도를 13GiB로 두고 새 복사본을 시험했다. 여울 샘플에서 19개 분리 레이어, 메시 170개, 표정 31개와 7초 전신 영상을 확인했다. RTX 5080 실기와 선택형 대형 생성 모델의 동시 구동은 검증하지 않았다.
- 다른 PC에서 이어서 개발하려면 [CLAUDE.md](CLAUDE.md), [버전별 시행착오](docs/HISTORY.md), [검사 데이터](docs/validation-51.json)를 순서대로 읽는다.
