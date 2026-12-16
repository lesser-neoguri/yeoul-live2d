# 여울 Live2D 런타임 모델

`Yeoul/` 폴더 전체가 한 모델입니다. VTube Studio의 모델 폴더 열기 기능으로 `Live2DModels` 위치를 열고 그 아래에 `Yeoul`을 넣어 주세요. 첫 실행 시 자동 설정을 선택하면 표준 파라미터를 추적 입력에 연결할 수 있습니다. 표정 전환은 앱의 단축키 설정에서 `expressions` 폴더의 파일을 지정하세요. [VTube Studio 모델 설치 안내](https://github.com/DenchiSoft/VTubeStudio/wiki/Loading-your-own-Models)

카메라 없이 고개 돌리기를 보려면 VTube Studio의 단축키 설정에서 애니메이션 재생 동작에 `motions/Turn.motion3.json`을 지정하고 해당 단축키를 누르세요. 6초 동안 시선과 고개, 어깨가 차례로 움직이며 화면 왼쪽과 오른쪽을 보고 정면으로 돌아옵니다. 한 번씩 재생하는 모션입니다. 평소에는 `motions/Idle.motion3.json`을 대기 모션으로 선택하면 얼굴 추적을 유지하면서 호흡과 귀 움직임만 반복합니다. [VTube Studio 애니메이션 안내](https://github.com/DenchiSoft/VTubeStudio/wiki/Animations)

`Yeoul.model3.json`이 진입점이고 `Yeoul.moc3`은 Cubism 4.0용 실행 데이터입니다. Cubism Editor 편집 프로젝트인 `.cmo3`은 포함하지 않습니다. 이 모델은 별도의 웹 데모와 원화 레이어를 공유합니다. 위치, 물리 효과, 표정의 중간 동작은 각 엔진에 맞춰 별도로 조정합니다.

## 머리카락과 장식

머리카락을 메시 11개로 나눴습니다. 정수리와 핀은 머리 각도만 따라갑니다. 움직이는 머리카락 10개에 물리 파라미터 14개를 사용합니다. 양쪽 옆머리와 볼 옆머리 네 가닥은 중간과 끝이 따로 휘어집니다. 뿌리는 고정하고 끝으로 갈수록 움직임이 커집니다. 좌우 표기는 화면을 보는 사람 기준입니다.

| 부위 | 메시 이름 | 물리 파라미터 |
| --- | --- | --- |
| 목 뒤 머리카락 | `nape` | `ParamHairBack` |
| 정수리 | `crown` | 고정 |
| 양쪽 옆머리 | `sideL`, `sideR` | `ParamHairSideL`, `ParamHairSideR`, `ParamHairSideMidL`, `ParamHairSideMidR` |
| 양쪽 볼을 감싸는 머리카락 | `lockL`, `lockR` | `ParamHairLockL`, `ParamHairLockR`, `ParamHairLockMidL`, `ParamHairLockMidR` |
| 왼쪽, 가운데, 오른쪽 앞머리 | `fringeL`, `fringeC`, `fringeR` | `ParamHairFrontL`, `ParamHairFront`, `ParamHairFrontR` |
| 이마 위로 말린 머리카락 | `forelock` | `ParamHairForelock` |
| 정수리 위 잔머리 | `curl` | `ParamHairCurl` |
| 꽃 장식과 머리핀 | `pin` | 고정 |

각 부분의 고정점, 깊이와 끝의 이동 거리는 `export.py`의 `TIPS`에서, 흔들림의 반응 속도는 `sidecars.py`의 `HAIR`에서 조절합니다. 웹 모델과 같은 모양을 유지하려면 `web/hair.js`의 대응값도 함께 조정하세요.

## 제작 구조

- `atlas.cjs`가 `layers/`의 동일 좌표계 PNG를 2048×2048 텍스처에 간격을 두고 배치합니다. 빌드하면 `native/atlas.json`에 레이어마다 원래 캔버스 상의 위치 `x, y`, 텍스처 안의 위치 `u, v`, 여백을 포함한 크기 `w, h`가 저장됩니다. 단위는 픽셀이며 좌상단이 원점입니다.
- `export.py`가 몸과 목의 연결, 머리 회전축, 얼굴의 곡면 투영과 턱선의 각도별 변화, 독립적인 귀와 눈동자, 눈 깜빡임, 입 움직임을 메시와 디포머에 기록합니다. 정수리와 귀 뿌리, 옆머리는 같은 곡면에서 회전합니다. 목 뒤의 머리카락은 턱 아래에서 반대 방향으로 감기고 앞머리는 눈과 볼을 일부 가립니다. 턱 밑의 그림자는 턱과 함께 회전하며 몸통 레이어의 불투명한 부분에만 나타납니다. 레이어명 L/R은 화면 기준, 눈과 눈썹의 파라미터 L/R은 캐릭터 기준입니다.
- `sidecars.py`는 표정 4종, 호흡과 귀가 움직이는 8초 대기 모션, 양쪽으로 고개를 돌리는 6초 시연 모션, 머리카락 10곳과 귀의 물리 효과, 파라미터 표시명과 모델 설정을 생성합니다.
- `validate.py`는 Purism Core로 바이너리를 읽고 각 파라미터가 실제로 지오메트리 또는 불투명도를 바꾸는지 확인합니다. 좌우 회전 끝점에서 가까운 눈과 먼 눈의 너비 비율, 코와 입, 턱, 앞머리와 뒷머리의 이동 거리를 비교합니다. 14개 머리카락 물리 파라미터를 하나씩 움직여 지정한 머리카락만 움직이는지 확인하고, 고개 각도 45개 조합에서 머리카락과 귀의 움직임이 얼굴과 턱에 전달되지 않는지 검사합니다. 무작위 자세 100개, 동작 범위 끝점 54개, 머리 각도와 귀 및 머리카락 움직임을 조합한 자세 864개, 입 모양과 벌림을 조합한 자세 60개, 초당 60회 간격으로 양 끝을 포함해 추출한 `Turn` 모션의 자세 361개를 합쳐 총 1,439개 자세에서 삼각형이 뒤집히지 않는지 확인합니다. 별도로 216가지 자세에서 원화의 불투명한 영역을 표본 추출해 귀와 머리카락, 턱과 목의 겹침 면적을 추정합니다. 모션 파일의 베지에 곡선을 직접 읽고 추출한 파라미터를 런타임에 적용합니다. `--render`를 쓰면 `render.cjs`가 런타임에서 받은 좌표와 텍스처로 비교 이미지를 그립니다.

## 다시 빌드하기

프로젝트 최상위 폴더에서 실행합니다. 이미 완성된 `Yeoul/`은 이 절차 없이 바로 사용할 수 있습니다. 아래 절차는 변경된 레이어를 반영할 때 사용합니다. 기존 `Yeoul/`의 동명 파일을 갱신합니다.

```sh
npm ci
python3 -m venv /tmp/yeoul-moc3-venv
/tmp/yeoul-moc3-venv/bin/python -m pip install 'numpy==2.0.2'
/tmp/yeoul-moc3-venv/bin/python -B native/export.py
```

텍스처와 좌표를 그대로 두고 동작만 수정할 때는 위 마지막 명령에 `--reuse-atlas`를 붙입니다.

확인 환경은 macOS arm64, Python 3.9, Node.js 22입니다. 원화 위치나 크기를 바꾸면 `export.py`의 중심점, 목 위치, 눈 감는 위치와 가중치도 맞춰 주세요.

## 호환 런타임에서 검사하기

macOS의 Clang과 [Purism Core 1.1.0](https://github.com/SakuraMotion/PurismCore/releases/tag/v1.1.0)을 사용합니다. 공식 VTube Studio 앱, 카메라 입력이나 실시간 물리 재생을 검증하는 절차는 별도입니다.

```sh
envdir=/tmp/yeoul-moc3-venv
curl -fsSL https://github.com/SakuraMotion/PurismCore/releases/download/v1.1.0/PurismCoreBundle-v1.1.0.h -o "$envdir/PurismCore.h"
echo "56387c85c5978da63e364492bb50ecd4220f9998e27a376691d15c1de51c3913  $envdir/PurismCore.h" | shasum -a 256 -c - &&
clang -x c -DPURISM_CORE_IMPLEMENTATION -DPSM_COMPAT_VERSION=0x05010000L -dynamiclib -O2 "$envdir/PurismCore.h" -o "$envdir/libpsm.dylib"
"$envdir/bin/python" -B native/validate.py "$envdir/libpsm.dylib" --render /tmp/yeoul-moc3-check.png --icon
```

`--icon`을 붙이면 기본 자세로 그린 `Yeoul/icon.png`도 갱신합니다. `--turn`을 사용하면 정면과 좌우 회전 결과를 비교할 수 있습니다. `--extremes`를 붙이면 회전과 기울임 한계의 자세를 그려 목과 귀의 연결부를 확인할 수 있습니다. `--hair`는 머리카락을 부위별로 나누어 보여 줍니다. `--springs`는 물리 파라미터에 최솟값과 최댓값을 직접 넣어 모발 끝의 움직임을 비교합니다. 한 번에 하나의 옵션을 사용합니다.

겹치는 머리카락 사이로 배경이 보이는지도 검사할 수 있습니다. 아래 명령은 고개 각도와 머리카락 움직임을 조합한 54가지 자세를 렌더링합니다. 얼굴과 머리카락 안쪽의 가로 495픽셀, 세로 380픽셀 영역에서 알파값이 125 미만인 픽셀을 찾습니다.

```sh
"$envdir/bin/python" -B native/validate.py "$envdir/libpsm.dylib" --seams
```

## 자동 생성 아바타의 의상과 전신 움직임

버전 22에서는 골반의 이동과 몸통 회전을 함께 계산한다. `body_motion.leg_axes`가 있으면 추정한 허벅지와 정강이의 길이에서 각 다리의 수직 이동량을 구하고, 발목으로 갈수록 변위를 줄인다.

`portrait_volume.py`는 상의 너비와 실루엣을 측정할 수 있는 영역에서 입체 표면을 근사한다. `body_motion.chest.surface`가 있으면 `topwearVolume`에 앞면을, `topwearReturnL/R`에 회전하면서 드러나는 옆면을 저장한다. 관찰할 수 없는 옆면은 원래 옷의 가장자리 색과 음영으로 추정한다. `topwearLining`은 소매 아래의 원본 천을 복원해 골격을 따라간다. 가슴 물리는 상의 바탕과 안감에 전달되지 않도록 구성한다. 각 정점의 3차원 좌표를 회전한 다음 2차원 키폼으로 저장하므로 실행 시 별도 3D 엔진이 필요 없다. 상의 경계가 불명확하면 기존 가슴 디포머를 유지한다.

아바타 만들기와 기존 PSD 재리깅은 `auto_export.py`를 통해 `portrait_fabric.bind`를 호출한다. `rig.json`의 `body_motion.version`이 21 이상이면 `body_motion.fabric`에서 실제로 분리된 메쉬 이름, 좌우 소매, 물리 채널과 정점 변형 제한을 확인할 수 있다.

- 몸통과 팔다리가 자세를 결정한다. 의상은 해당 자세를 물려받고, 상의와 앞뒤 자락, 양쪽 소매의 각 정점에 두 단계의 관성을 적용한다. 허리선과 손으로 잡은 곳은 움직임을 제한한다.
- 팔과 소매가 같은 레이어면 어깨·팔꿈치·손목, 팔 너비, 피부색과 접촉점을 기준으로 소매를 나눈다. 손이 얼굴에 닿거나 경계가 불분명하면 원래 파츠를 유지한다. 가려진 몸 전체를 복원하지 않는다.
- `validate_auto.py`는 옷감만 움직였을 때 보호할 부위에 생긴 변위와 삼각형 뒤집힘을 검사한다. 결과는 `geometry-checks.json`의 `fabric`과 `flipped_triangles`에 기록한다.

같은 PSD에서 만든 두 모델의 폴더에 각각 `rig.json`이 있어야 한다. 저장소 루트에서 다음 명령을 실행하면 6초 비교 영상과 같은 이름의 측정 JSON이 생성된다.

```powershell
python tools/compare-fabric.py old/AutoAvatar.model3.json new/AutoAvatar.model3.json compare.mp4 --label "전신 움직임"
```

왼쪽은 기존 모델, 중앙은 수정본, 오른쪽은 수정본의 메쉬와 추정 관절이다. 노란 점은 관절과 가까운 메쉬 정점에 표시한다. 측정치는 같은 자세에 의상과 머리 물리를 적용하기 전후의 최대 정점 이동 거리이며 모델 좌표계의 픽셀 단위다.

## 자동 생성 아바타의 헤어 리깅과 비교 영상

헤어 리깅 v13은 정렬한 원화에서 눈 사이 거리를 단위로 삼아 머리 길이를 측정한다. `native/hair_dynamics.py`는 앞뒤 머리의 길이와 개별 가닥의 곡선 길이에 맞춰 진자 길이와 반응 시간을 조정한다. `native/auto_export.py`는 앞머리의 실제 끝 높이에 맞춰 디포머와 정점 간격을 정하고 `native/portrait_motion.py`는 가닥의 두 번째 굽힘에 첫 번째 회전을 전달한다.

동일한 원화의 이전 모델과 새 모델을 비교하려면 두 폴더에 모델과 `rig.json`을 함께 둔다.

```powershell
python tools/compare-fringe.py old/AutoAvatar.model3.json new/AutoAvatar.model3.json output --label "073"
```

- `compare.mp4`는 같은 추적 입력으로 두 모델의 머리를 확대한다. 마지막 4초에는 앞에서 계산한 60Hz 동작을 초당 30프레임으로 다시 재생한다.
- `structure.mp4`의 왼쪽은 측정 관절, 가운데는 대표 가닥의 기준 곡선이다. 두 표시 모두 중립 자세의 삼각형에 연결해서 움직이는 정점 좌표를 따라간다. 오른쪽은 가려짐과 투명도를 반영해 렌더링한 실제 삼각형이다.
- `--quick` 옵션을 붙이면 전체 영상을 만들기 전에 여섯 자세의 PNG를 확인할 수 있다.

## 외부 코드

- `moc3/io.py`, `moc3/_layout.py`, `moc3/build.py`는 [live2d-autorig-claude의 9c21423](https://github.com/realwandering/live2d-autorig-claude/tree/9c21423559cd4dafebf4c4304f1b2dacdd9f7d31/src)을 바탕으로 작성했습니다. 패키지 경로, 메시 자료형, 키폼마다 다른 불투명도, 설명 일부를 조정했습니다. Copyright © 2026 henceketh, [MIT 라이선스](moc3/LICENSE).
- 섹션 정의의 출처와 테스트 런타임은 [Purism Core](https://github.com/SakuraMotion/PurismCore)입니다. Copyright © 2026 Sakura Motion Project, [MIT 라이선스](moc3/LICENSE.PurismCore). 실행용 모델에 런타임 바이너리는 포함하지 않습니다.
- [Live2D 표준 파라미터 안내](https://docs.live2d.com/en/cubism-editor-manual/standard-parameter-list/)
