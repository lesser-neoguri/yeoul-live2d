# 빌드와 검증

저장소 루트에서 Node.js 22와 npm으로 `npm ci`를 실행합니다. 브라우저 데모는 저장소에 포함된 Live2D 텍스처와 좌표를 읽으므로 웹 개발만 할 때는 Python이나 Cubism Editor를 설치할 필요가 없습니다.

| 명령 | 결과 |
| --- | --- |
| `npm start` | 브라우저용 파일을 만든 다음 루프백 주소에서 데모를 실행합니다. 기본 포트는 8765이고 환경 변수 `PORT`로 바꿀 수 있습니다. |
| `npm run bundle` | `art/model.js`, 표정 아이콘, 오프라인 단일 파일 `Yeoul.html`을 만듭니다. |
| `npm test` | 최신 번들을 만든 뒤 메시, 회전, 레이어, 물리 동작과 모의 추적 입력을 검사합니다. |
| `npm run psd` | `layers/`의 PNG로 `Yeoul.psd`를 만들고 다시 읽어 구조를 검사합니다. |
| `npm run hair` | 레이어 구성표와 PNG 묶음을 만듭니다. 압축에는 `zip` 명령이 필요합니다. |
| `npm run preview` · `npm run hair-preview` | 동작 시연과 헤어 분해 영상을 만듭니다. PATH에 FFmpeg를 설치하거나 `FFMPEG`에 실행 파일 경로를 지정합니다. 한글 글꼴이 필요합니다. |

## 원화나 모델을 바꿀 때

[Live2D 빌드 준비와 호환 런타임 설치](../native/README.md)를 마친 macOS 환경에서 아래 순서로 실행합니다. `npm run art`는 원화에서 레이어를 다시 그려 기존 PNG를 덮어씁니다. 직접 수정한 PNG를 사용하려면 이 단계를 건너뛰고 [내보내기 명령](../native/README.md#다시-빌드하기)부터 실행합니다.

```sh
npm run art
npm test
npm run psd
npm run hair
npm run preview
npm run hair-preview
zip -r -X Yeoul-Live2D.zip Yeoul -x '*.DS_Store'
```

웹 파일만 바꾼 뒤에는 브라우저에서 `index.html`을 새로고침합니다. 단일 HTML을 다시 배포하려면 `npm run bundle`을 실행합니다. 배포할 때 `Yeoul.png`와 `Yeoul-hair.png`를 각각 `docs/portrait.png`, `docs/hair.png`로 갱신하면 저장소 미리보기도 바뀝니다.

## 현재 작업본 검사 범위

- 웹 모델 510프레임에서 삼각형 방향과 표정 5종, 12개 레이어 표시 및 복원, 10개 머리카락의 개별 움직임을 확인합니다. 315개 자세에서 귀와 머리, 턱과 목 사이의 틈을 검사합니다.
- 초당 30·60·120프레임에서 빠르게 방향을 바꿔도 얼굴이 출렁이지 않는지 검사합니다. 눈동자, 눈썹, 입꼬리, 입 오므리기와 턱 그림자를 확인하고 324가지 표정 조합을 검사합니다. 얼굴 추적은 모의 입력과 빈 프레임을 사용합니다.
- Live2D는 Purism Core 호환 런타임으로 33개 파라미터와 1,439개 자세를 검사했습니다. 별도로 54개 자세에서 내부에 빈 픽셀이 생기는지 확인했습니다.
- 위 검사는 Windows에서 통과했습니다. 실제 VTube Studio의 물리 재생 및 카메라·마이크 입력은 별도로 확인해야 합니다. [한 장에서 자동 생성한 실험 모델](LOCAL-AUTOMATION.md)은 위 수치에 포함되지 않습니다.
