# 로컬 얼굴 추적

`landmarker.js`에는 다음 파일의 원본 바이트를 각각 gzip으로 압축하고 Base64로 인코딩해 담았습니다. 별도 설치 없이 로컬 파일을 열어 쓸 수 있도록 일반 스크립트 형식으로 묶었습니다.

| 항목 | 출처 | 파일 |
| --- | --- | --- |
| MediaPipe Tasks Vision 1.4.0 | [Google의 npm 패키지](https://www.npmjs.com/package/@mediapipe/tasks-vision/v/1.4.0) | `vision_bundle.js`, `wasm/vision_wasm_internal.js`, `wasm/vision_wasm_internal.wasm` |
| MediaPipe Face Landmarker float16 v1 | [Google 제공 모델](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task) | `face_landmarker.task` |

Google LLC 및 MediaPipe 기여자. [Apache License 2.0](./LICENSE)과 [패키지의 제3자 고지](./NOTICE)를 함께 제공합니다. [모델 라이선스 안내](https://github.com/google-ai-edge/mediapipe-samples/issues/407)와 [웹 개발 문서](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker?tab=Web)도 참고하세요.

원본 모델의 SHA-256은 `64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff`입니다.

## 카메라와 데이터

사용자가 얼굴 추적을 켜면 브라우저에서 카메라 권한을 요청합니다. 추적용 카메라는 오디오를 수집하지 않습니다. 영상은 브라우저의 워커에서 처리하고 프레임마다 분석이 끝나면 해제합니다. 워커는 얼굴 방향, 기울기, 양쪽 눈의 열린 정도, 입의 열린 정도와 미소 값을 화면으로 전달합니다. 워커에서 사용하는 `fetch`는 메모리에 만든 로컬 Blob만 허용하므로 SDK의 사용 통계 전송도 차단됩니다.

Chrome 최신 버전에서 카메라 권한과 WebGL 2를 사용할 수 있어야 합니다. 로컬 파일에 카메라 사용을 허용하지 않는 브라우저에서는 localhost 또는 HTTPS로 여세요.
