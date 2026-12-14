# NeuroScope

**교육용 Brain MRI Analysis PACS** — 뇌 MRI의 등록, 조회, 영상처리, 판독 업무 및 AI 정량 분석을 하나의 웹서비스로 연결하는 대학 팀 프로젝트입니다. 실제 임상 진단이나 치료 결정을 위한 의료기기가 아닙니다.

- 개발: 전북대학교 초급프로젝트 팀 (박현 · 송경찬)
- JCloud 서비스: <https://neuroscope-jbnu.duckdns.org:33206> (승인 계정 필요)
- 배포 및 복구: [JCloud 운영 가이드](docs/jcloud-deployment.md)
- AI 모델 설치·검증: [SynthSeg 실행 가이드](docs/ai-setup.md)

## 1. 문제 정의와 목표

MRI 영상은 여러 단면과 검사 기록을 함께 관리해야 하며, 검사 배정과 판독 결과 변경 과정도 추적할 수 있어야 합니다. NeuroScope는 교육용 PACS 환경에 영상처리 및 사전학습 AI 분석을 연결하고, 판독의가 먼저 판단한 뒤 AI 정량 지표로 교차 확인할 수 있는 업무 흐름을 목표로 합니다.

## 2. 주요 기능 및 구현 상태

2026-12-15 기준 구현 상태입니다. main 병합과 실제 배포·기능 검증을 구분하여 기록합니다.

| 기능 | 내용 | 상태 |
|---|---|---|
| 인증·권한 | Firebase Authentication, Custom Claims, 세 역할 | main 반영 |
| 영상 관리 | DICOM 등록, 검사·환자 검색, JCloud 디스크 저장 | main 반영 |
| MRI 뷰어 | 환자 공간 좌표 정렬, 단면 이동, 밝기·대비, 메타데이터 | main 반영 |
| 검사 업무 | 상태 전이, 배정, 잠금, 제출·확정, 재촬영·보완, 변경 이력 | main 반영 |
| 영상처리·ROI | CLAHE, bilateral, Gaussian, Otsu, 품질 지표 및 사각형 ROI | main 반영 |
| 처리 기록 | 조건·출력 해시 저장, 동일 조건 재계산 | main 반영 |
| 검토 이력 | 상태 변경, 제출 원문, 처리 기록, AI 기록 조회 기반 | main 반영 (#25) |
| AI 분석 | SynthSeg 뇌 구조 분할, MTA·Evans 지표, ADNI 그룹 비교 | main 반영 (#21, #30, #31) |
| 이전 검사 비교 | 동일 환자의 이전 MRI 해마 위치 비교 | main 반영 (#23), ADNI 추적 검증 스크립트 (#34) |
| 추가 권한·속도 개선 | 배정 기준 조회 제한, 저장 트랜잭션, 헤더 캐시, AI 이력 메타데이터 | main 반영 (#27) |
| 대시보드 | AI 상태·역할별 조회·시리즈 바로가기 | main 반영 (#32) |
| AI 실패 재시도 | 기존 권한과 업무 상태 조건을 유지한 재분석 버튼 | main 반영 (#35) |

## 3. 시스템 구성

```mermaid
flowchart TD
  U[사용자 브라우저] -->|HTTPS| N[Nginx / JCloud]
  N -->|Reverse proxy + WebSocket| W[Streamlit / systemd]
  W --> A[Firebase Authentication]
  W --> F[Cloud Firestore]
  W --> D[JCloud 영구 디스크: data/dicom]
  W --> C[dcm2niix]
  C --> S[SynthSeg 전용 Python 환경]
  S --> R[분할 및 정량 결과]
  R --> W
```

DuckDNS는 도메인을 JCloud 외부 주소로 연결합니다. HTTPS는 Let's Encrypt 인증서로 Nginx에서 종료하며, Streamlit은 서버 내부 `127.0.0.1:8501`에만 바인딩합니다. 웹과 AI 환경은 NumPy/TensorFlow 의존성 충돌을 피하기 위해 분리합니다.

| 구성 | 기술 |
|---|---|
| 웹 | Python 3.12, Streamlit |
| 인증·업무 데이터 | Firebase Auth, Cloud Firestore |
| 의료영상 | pydicom, NumPy, OpenCV, nibabel |
| AI | SynthSeg 1.0, Python 3.11, TensorFlow 2.15.1 |
| 배포 | JCloud Ubuntu 24.04 LTS, Nginx, systemd, DuckDNS |

## 4. 역할 및 업무 흐름

| 역할 | 주요 업무 |
|---|---|
| `registrar` 등록 담당자 | 영상 등록, 품질 확인, 재촬영 요청 |
| `reviewer` 판독의 | 배정된 검사 판독, 잠금 획득, 판독 제출 |
| `manager` 판독 관리자 | 판독의 배정, 보완 요청, 잠금 해제, 최종 확정 |

```mermaid
flowchart LR
  A[접수] --> B[점검 완료] --> C[배정] --> D[판독 중] --> E[판독 제출] --> F[판독 완료]
  B -->|재촬영| A
  C -->|재촬영| A
  D -->|재촬영| A
  D -->|관리자 잠금 해제| C
  E -->|보완 요청| C
```

업무 변경은 Firestore 트랜잭션을 사용하고 revision 및 변경 이력을 저장합니다. AI 정량 결과 공개는 `workflow_service.ai_visible()`의 정책에 따라 판독 제출 이후로 제한하는 설계입니다. #23의 판독 전 변화 위치 안내는 정량 결과와 구분되며 독립 판독에 영향을 줄 수 있다는 한계가 있습니다. 뷰어 배정 제한 및 처리 저장 권한은 #27에서 강화했습니다. #32 대시보드는 정량 수치를 표시하지 않으며, 영상 변경에 따른 재분석 필요 여부는 AI 분석 화면에서 확인합니다.

## 5. 로컬 실행 (Windows PowerShell)

Python 3.12 및 Git 설치 후 저장소 접근 권한이 있는 계정으로 실행합니다.

```powershell
git clone https://github.com/Hyusicul/NeuroScope.git
cd NeuroScope
py -3.12 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install pytest
python -m pip check
```

### Firebase 설정

1. 교육용 Firebase 프로젝트에서 Email/Password Authentication 및 Cloud Firestore를 활성화합니다.
2. 승인받은 개발자만 서비스 계정 키를 발급·관리하고 저장소 루트의 `serviceAccountKey.json`에 안전하게 보관합니다.
3. `.streamlit/secrets.toml`을 생성합니다. 아래 값은 모두 예시이며 실제 값은 별도 전달합니다.

```toml
[firebase]
api_key = "REPLACE_WITH_FIREBASE_WEB_API_KEY"
project_id = "REPLACE_WITH_PROJECT_ID"
allowed_uids = []
invite_code = "REPLACE_WITH_STRONG_RANDOM_INVITE_CODE"
```

승인된 Firebase 계정에 역할을 부여할 때만 관리자 권한으로 아래 스크립트를 실행합니다. 이후 해당 계정은 다시 로그인해야 합니다.

```powershell
python set_user_role.py "REPLACE_WITH_ACCOUNT_EMAIL" reviewer
```

역할은 `registrar`, `reviewer`, `manager` 중 하나입니다. 실제 비밀번호, 초대 코드, 토큰, 키 파일은 GitHub·보고서·스크린샷에 포함하지 않습니다. Admin SDK를 사용하므로 서비스 코드에서 권한 확인이 필수이며, Firestore 클라이언트 접근도 불필요하게 열어 두지 않습니다.

### 실행 및 테스트

```powershell
python -m pytest tests -q
python -m streamlit run app.py
```

브라우저에서 <http://localhost:8501>로 접속합니다. AI 실행 환경은 [별도 가이드](docs/ai-setup.md)를 참조합니다. Firestore를 공유하더라도 DICOM 원본은 각 컴퓨터의 파일시스템에 있으므로 로컬에 원본이 없는 시리즈는 열 수 없습니다.

## 6. 프로젝트 구조

```text
NeuroScope/
├── app.py                    # Streamlit 메뉴·화면 진입점
├── firebase_service.py       # 인증, 계정, Firestore 연결
├── dicom_service.py          # DICOM 검증·저장
├── pacs_viewer.py            # 환자 관리 및 MRI 뷰어
├── workflow_service.py       # 검사 상태 전이 및 권한
├── workflow_view.py          # 검사 업무 화면
├── processing_service.py     # 처리 기록 저장·재현
├── processing_view.py        # 처리 기록 화면
├── history_service.py        # 검토 이력 조회
├── history_view.py           # 검토 이력 화면
├── ai_service.py             # AI 결과·판독 저장 및 권한
├── ai_view.py                # AI 분석 및 이전 검사 비교
├── access_service.py         # 검사별 접근 권한
├── source_identity.py        # 데이터 출처 및 환자 식별
├── nav.py                    # 메뉴 이동 및 시리즈 선택 상태
├── ai/                       # 분할, 지표, ROI, 영상처리 알고리즘
├── scripts/                  # 비교 실험 및 ADNI 분석
├── tests/                    # 자동 테스트
├── docs/                     # 설치·운영 가이드
├── requirements.txt
└── requirements-ai.txt
```

`data/`, `results/`, `models/`, 인증 정보, 가상환경은 버전 관리 대상이 아닙니다.

## 7. 저장 구조

| 위치 | 데이터 |
|---|---|
| Firestore `patients`, `studies`, `series` | 환자 코드, 검사·시리즈 메타데이터 및 원본 경로 |
| Firestore `users` | 승인 사용자 및 역할 관련 정보 |
| Firestore `history` | 상태 변경 및 판독 제출 원문 |
| Firestore `processing` | 알고리즘, ROI, 원본 식별·결과 해시 |
| Firestore `ai_results`, `ai_readings` (#21) | 시리즈별 최근 AI 실행 및 구조화 판독 입력 |
| JCloud `data/dicom/<study_uid>/<series_uid>/` | DICOM 원본 |
| JCloud `data/ai/` (#21) | AI 분석 중간·결과 파일 |

AI 실행 기록은 시리즈별 최신 결과이며 전체 재분석 이력을 보존하는 로그가 아닙니다.

## 8. 검증 기록 및 한계

| 검증 | 결과 | 근거 |
|---|---|---|
| 통합 main Windows | 223 passed (10.29초) | `39048ea` |
| #17 Windows | 239 passed (7.33초) | `47494e9` |
| #19 Windows | 242 passed (6.14초) | `eb35820` |
| #25 Windows | 254 passed (5.14초) | `c35fff4` |
| #21 + main 임시 병합 Windows | 303 passed, 경고 1개 (16.28초) | `10b2259` + `709977f` |
| #27 반영 후 main Windows | 325 passed (6.57초) | #21·#27 병합 후 |
| #21·#23·#27·#28 통합 main Windows | 346 passed (14.09초) | `b39dfb7` |
| #30 Windows | 361 passed, 경고 1개 (21.44초) | `50c7c49` |
| #31·#32 통합 Windows | 365 passed, 경고 1개 (10.09초) | `8f9bbd2` + `acc495f` + `5bfeb3a`; 병합 main `421c6f1` |

| #35 통합 Windows | 367 passed, 경고 1개 (14.99초) | `ba4dad9` + `0b43ccd`; 병합 main `4dac95b` |

위 자동 테스트는 Windows 개발 환경에서 수행했습니다. 경고 1개는 의도적으로 잘못된 DICOM UID를 입력하는 테스트에서 발생했습니다. 자동 테스트 통과가 임상 정확도 또는 실제 서버 성능 검증을 의미하지는 않습니다.

### JCloud 검증 기록 (2026-12-14)

- 16:31: `2b3754c` 배포 후 VM 재부팅, 서비스 자동 시작, Swap 4 GiB 활성화, DICOM 939장 SHA-256 무결성 확인.
- 동일 공개 MRI의 SSH 직접 추론: 4스레드는 18.952초 후 `std::bad_alloc` 실패, 1스레드는 106.410초에 성공(모델 예측 58초, 분할 NIfTI 및 부피 CSV 생성). SynthSeg 1.0, crop 160, fast 모드 유지.
- 19:50경: `8f9bbd2` (#30) 배포, `SYNTHSEG_THREADS=1` 설정, DICOM 1,407장 백업 및 SHA-256 무결성 검증, pip check 및 서비스 health 확인.
- 23:26 이후: `421c6f129b0cccafa90cd5ec617898eb5f409df8` (#31·#32) JCloud 재배포 완료. DICOM 1,407장 백업 및 SHA-256 무결성 검사 PASS, pip check 정상, NeuroScope·Nginx active, Streamlit health `ok`, `SYNTHSEG_THREADS=1` 유지 확인. 팀원도 외부 사이트에서 #31·#32 반영을 확인했습니다.
- 이후 #33 문서 갱신 및 #34 오프라인 ADNI 검증 스크립트가 main에 병합되었습니다 (`b5e071b24bc230d2912edc610c731de9acf85a2b` 기준). 웹 실행 코드는 변경되지 않았습니다. 제출 전 최종 GitHub 커밋과 JCloud 실행 SHA를 다시 일치시켜 확인합니다. 웹 AI 실행·저장·표시 최종 검증은 별도 확인이 필요합니다.
- 2026-12-15: #35 AI 분석 실패 후 재시도 기능 병합 (`4dac95b972c56071b7c25a80164035c4102ebf3f`), Windows 통합 테스트 367개 통과. [PR #35](https://github.com/Hyusicul/NeuroScope/pull/35) 참조. JCloud 재배포와 실제 실패 검사 재실행 검증은 아직 별도 확인이 필요합니다.
- 실제 추론 최대 메모리·Swap 및 반복 실행 안정성은 별도 측정이 필요합니다.

근거: [JCloud 추론 검증 및 협업 기록](https://github.com/Hyusicul/NeuroScope/issues/10#issuecomment-7695016037), [#30 배포 기록](https://github.com/Hyusicul/NeuroScope/pull/30#issuecomment-7696291961), [#31](https://github.com/Hyusicul/NeuroScope/pull/31), [#32](https://github.com/Hyusicul/NeuroScope/pull/32), [최종 기능 재배포 기록](https://github.com/Hyusicul/NeuroScope/issues/10#issuecomment-7702771120), [외부 사이트 반영 확인](https://github.com/Hyusicul/NeuroScope/pull/34#issuecomment-7703131123).

- 공개 MRI: Zenodo 7213153, CC BY 4.0 (<https://doi.org/10.5281/zenodo.7213153>). 시연용 변형 MRI는 가상 증례이며 실제 환자의 진단 성능 검증에 사용하지 않습니다.
- ADNI 그룹 비교: AD 30명과 CN 30명의 표본에서 해마 보정 부피 AUC 0.91. 같은 표본에서 도출한 비교 결과이며 독립 검증된 치매 진단 정확도가 아닙니다. MCI 제외, 제한된 장비·연령 범위, 소규모 표본 등의 한계가 있습니다.
- ADNI 추적 MRI 탐색적 검증 (#34, 송경찬 수행): 총 77쌍 분석 성공(실패 0건 보고). 1년 추적 CN 20쌍의 해마 연간 변화율은 −1.65 ± 2.10%, AD 19쌍은 −3.09 ± 3.02%이며, 변화 표시 구간(좌우 총 24칸)의 평균은 각각 0.5칸과 2.7칸입니다. 3개월 재촬영 CN 15쌍 중 6쌍에서도 변화 표시가 나타났습니다. 단기간 실제 생물학적 변화도 가능하므로 이를 순수 측정 오차로 단정하지 않으며, 변화 표시는 우선 확인 위치 안내일 뿐 확정적 위축 판정이나 질병 진단이 아닙니다. 재현 스크립트: [`scripts/adni_followup.py`](scripts/adni_followup.py), [`scripts/adni_longitudinal.py`](scripts/adni_longitudinal.py). [PR 및 팀원 검증 결과](https://github.com/Hyusicul/NeuroScope/pull/34).
- SynthSeg 전체 라벨 부피는 실제 두개강 부피의 근사값이며, Evans index 두개 폭도 분할 구조 기반 근사입니다. 수치 하나로 질환을 진단하지 않습니다.
- ADNI 원본·개인별 결과는 이용 조건에 따라 재배포하지 않습니다. 실제 환자 식별 정보가 포함된 의료영상은 서비스에 등록하지 않습니다. 환자 코드 해시만으로 DICOM 원본의 비식별화가 보장되지 않습니다.

## 9. 팀 기여 및 협업

| 담당 | 주요 기여 및 PR |
|---|---|
| 박현 (`Hyusicul`) | PACS 웹·인증 (#1, #5), 업무 흐름 (#12), 영상처리 웹 통합 (#16), 이력 조회 (#25), 권한·성능 보완 (#27), JCloud 배포 및 단일 스레드 추론 성공 검증 (#10), 중복 메뉴 정리 (#29), 운영 문서 갱신 (#33), 팀원 코드리뷰·Windows 검증 |
| 송경찬 (`Song-kyeong-chan`) | SynthSeg (#3), 영상처리·ROI 알고리즘 (#7), MTA·Evans (#9), AI 코드 개선 (#15), 저메모리 설정 (#17), ADNI 비교 (#19), AI 웹 연동 (#21), 이전 검사 비교 (#23), 스레드 설정·로고·가상 증례 (#30), MTA 경고 (#31), 대시보드 AI 상태 (#32), ADNI 추적 MRI 검증 (#34), AI 실패 후 재시도 (#35), 시연 영상 데이터 등록 및 코드리뷰 |

Issue → 브랜치 → 구현 → 테스트 → PR → 상호 리뷰 → 병합 → 배포 순서로 협업합니다. 생성형 AI 도구를 코드·문서 초안 및 디버깅에 활용했으며, 실제 적용·검토·검증 기록은 PR과 Issue를 참조합니다.

## 10. 최종 배포 확인

- [x] #35까지 PR 병합 및 Windows 통합 테스트 367개 통과
- [x] 기능 코드 병합 SHA `421c6f1` 및 통합 테스트 365개 기록
- [x] #31·#32 기능 배포 SHA `421c6f1` 및 서비스 health 확인
- [ ] 제출 기준 최종 main SHA와 JCloud 실행 SHA 일치 확인 (#33·#34 및 후속 문서 변경 포함)
- [ ] 세 역할의 외부 기능과 권한 차단 검증
- [x] 공개 MRI SSH 직접 추론 성공 및 실행 시간 기록
- [ ] 웹 AI 추론·Firestore 저장·화면 표시 및 최대 메모리·Swap 측정
- [x] VM 재부팅 후 기존 DICOM 939장 무결성 및 #30·#32 배포 후 각각 1,407장 무결성 확인
- [ ] 최종 배포 후 외부 뷰어 재조회 및 이전 MRI 비교 확인
- [ ] 인증서 만료, 접근 계정, 시연 영상 및 제출 자료 점검

상세 명령은 [JCloud 운영 가이드](docs/jcloud-deployment.md)를 참조합니다.
