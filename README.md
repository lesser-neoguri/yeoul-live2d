# 여울 · Yeoul

## 원화 한 장으로 Live2D 만들기 · Studio 52

Windows에서 파츠와 깊이를 분리하고 얼굴·머리카락·옷에 리깅을 적용해 실행 모델을 만듭니다. RTX 5080 사용자는 [설치와 첫 모델 만들기](docs/RTX-5080.md)를 따라 설치한 뒤 **Yeoul5080.cmd**를 실행하세요. 처음에는 포함된 `art/yeoul.png`로 확인할 수 있습니다. 모델 가중치와 개인 테스트 원화는 별도입니다.

[처음 받았다면](START-HERE.md) · [Claude 인수인계](CLAUDE.md) · [버전별 변경 이유와 실패 사례](docs/HISTORY.md) · [검증 수치와 해시](docs/validation-51.json) · [선택 모델과 세부 기능](docs/LOCAL-AUTOMATION.md)

## 기본 데모

살구빛 단발과 작은 꽃핀을 한 여우 캐릭터입니다. 브라우저에서 마우스나 얼굴 움직임을 따라 고개를 돌립니다. 같은 원화로 만든 Live2D 모델과 편집용 레이어도 제공합니다.

<p align="center">
  <img src="docs/portrait.png" width="320" alt="여울의 기본 표정">
  <img src="docs/hair.png" width="460" alt="머리카락 11개와 꽃핀 1개의 위치와 모양">
</p>

## 이 작업본에서 사용하기

Windows에서 [YeoulStudio.cmd](YeoulStudio.cmd)를 더블클릭하면 [아바타 만들기](http://127.0.0.1:8765/create)가 열립니다. `npm start`로 실행했다면 여울 화면 위쪽에서 **아바타 만들기**를 누르세요.

- **AI 원화 생성**에서 설치한 Anima Base 1.0, Qwen Image 2.1 Turbo, MiniMax H3 Image 중 하나를 고르고 외모와 의상을 설명합니다. **원화만 먼저 만들기**로 확인하거나 바로 Live2D까지 만듭니다.
- **이미지 불러오기**에서는 이미 가지고 있는 원화 한 장으로 시작합니다. 배경 처리, 부위 분리, 리깅, 동작 영상 제작을 이 PC에서 실행합니다.
- **제작 기록**에서 원화와 결과 영상을 다시 확인하고 Live2D 모델, PSD와 파츠, 편집 초안을 받습니다. 자동 생성 파일은 기존 여울 모델과 별도 폴더에 저장됩니다.

모델과 실행 환경은 Git에 포함하지 않습니다. 설치 방법과 결과물의 차이는 [Windows 로컬 자동화 안내](docs/LOCAL-AUTOMATION.md)에 정리했습니다.

## 공개 버전 v5.0.0 실행하기

[**Yeoul.html 다운로드**](https://github.com/lesser-neoguri/yeoul-live2d/releases/download/v5.0.0/Yeoul.html) · [**v5.0.0 전체 파일**](https://github.com/lesser-neoguri/yeoul-live2d/releases/tag/v5.0.0)

다운로드한 `Yeoul.html`을 Chrome에서 엽니다. 이 파일 하나로 오프라인에서 실행할 수 있습니다. **T**로 좌우 회전을 재생하고 **L**로 레이어 목록을 열어 각 가닥을 켜고 끌 수 있습니다. **1–5**는 표정 전환, **S**는 투명 PNG 저장입니다.

카메라와 마이크는 직접 켤 때만 권한을 요청합니다. 입력은 기기 안에서 처리합니다. 로컬 파일에서 카메라를 허용할 수 없다면 아래 개발 서버로 실행하세요.

| 파일 | 용도 |
| --- | --- |
| [Live2D 모델](https://github.com/lesser-neoguri/yeoul-live2d/releases/download/v5.0.0/Yeoul-Live2D.zip) | 압축을 풀고 `Yeoul` 폴더 전체를 VTube Studio의 `Live2DModels`에 넣습니다. [설치와 모션 설정](native/README.md) |
| [레이어 PSD](https://github.com/lesser-neoguri/yeoul-live2d/releases/download/v5.0.0/Yeoul.psd) | 눈과 입의 대체 표정, 턱 그림자와 머리카락을 포함한 32개 이미지 레이어 |
| [헤어 PNG 모음](https://github.com/lesser-neoguri/yeoul-live2d/releases/download/v5.0.0/Yeoul-hair-layers.zip) | 1024×1612 캔버스에 정렬된 머리카락 11장과 꽃핀 1장 |
| [표정과 회전 영상](https://github.com/lesser-neoguri/yeoul-live2d/releases/download/v5.0.0/Yeoul.mp4) · [레이어 영상](https://github.com/lesser-neoguri/yeoul-live2d/releases/download/v5.0.0/Yeoul-hair.mp4) | 고개 움직임과 각 레이어를 따로 볼 수 있는 무음 영상 |

여울은 좌우 약 30도까지 고개를 돌리는 상반신 모델입니다. Live2D 파일은 실행용 `.moc3`이며 Cubism Editor의 `.cmo3` 편집 프로젝트는 포함하지 않습니다.

## 다른 PC에서 개발 이어가기

저장소에 접근할 수 있는 GitHub 계정으로 로그인합니다. GitHub Desktop에서 **Clone repository**를 선택하거나 Git과 Node.js 22를 설치한 뒤 아래 명령을 실행합니다.

```sh
git clone https://github.com/lesser-neoguri/yeoul-live2d.git
cd yeoul-live2d
npm ci
npm start
```

[로컬 데모](http://127.0.0.1:8765/) 또는 [레이어를 펼친 화면](http://127.0.0.1:8765/?layers)을 엽니다. GitHub Desktop으로 복제했다면 해당 폴더에서 마지막 두 명령만 실행하세요. `npm start`가 웹용 파일을 만들고 현재 PC에서만 접속할 수 있는 서버를 실행합니다.

Codex에서 복제한 폴더를 프로젝트로 열면 [작업 메모](AGENTS.md)에서 디자인 방향과 수정 위치를 확인할 수 있습니다. PC를 바꾸기 전에는 변경한 내용을 커밋하고 푸시하세요. 다른 PC에서 이미 복제해 둔 경우 로컬 변경 사항을 확인하고 `git pull --ff-only`로 갱신합니다.

## 파일 구성

| 위치 | 내용 |
| --- | --- |
| [web/](web/) · [index.html](index.html) | 화면, 표정과 동작, WebGL 및 소프트웨어 렌더러 |
| [art/](art/) · [layers/](layers/) | 원화, 생성 프롬프트, 같은 좌표로 정렬한 투명 PNG |
| [Yeoul/](Yeoul/) | Live2D 런타임 모델, 텍스처, 표정, 물리와 모션 |
| [native/](native/) | Live2D 생성기, 텍스처 배치와 검증 코드 |
| [tools/](tools/) | 레이어 분리, 내보내기, 로컬 서버와 테스트 |
| [tracking/](tracking/) | 오프라인 얼굴 추적 모델과 제3자 고지 |

[조작과 레이어 편집](docs/GUIDE.md) · [개발 및 검증](docs/DEVELOPMENT.md) · [MediaPipe 출처와 라이선스](tracking/ATTRIBUTION.md) · [Live2D 관련 외부 코드](native/README.md#외부-코드)
