# JCloud 배포 및 복구 가이드

2026-12-14 갱신. 기존 NeuroScope JCloud 인스턴스를 기준으로 정리한 운영 문서입니다. 신규 서버 설치 명령은 필요할 때만 실행합니다. 현재 운영 서버의 데이터·비밀 설정을 초기화하거나 삭제하지 마세요.

## 1. 운영 환경

| 항목 | 설정 |
|---|---|
| VM | JCloud student.medium, Ubuntu 24.04 LTS, 4 vCPU, RAM 4 GiB, 디스크 20 GiB |
| Swap | 4 GiB 구성 |
| 앱 | `/home/ubuntu/NeuroScope` |
| 웹 Python | `.venv/bin/python` (3.12) |
| AI Python | `/home/ubuntu/.venv-synthseg/bin/python` (3.11) |
| AI 모델 | `/home/ubuntu/tools/SynthSeg` |
| AI 실행 설정 | SynthSeg 1.0, crop 160, fast, `SYNTHSEG_THREADS=1` |
| Streamlit | `127.0.0.1:8501` |
| 운영 서비스 | `neuroscope.service`, `nginx.service` |
| HTTPS | Nginx 443 → JCloud 외부 33206 |
| 외부 주소 | <https://neuroscope-jbnu.duckdns.org:33206> |

JCloud VM이 실행 중이고 두 서비스가 정상이라면 개인 PC와 SSH 터미널을 종료해도 서비스는 유지됩니다. VM 삭제 또는 중지는 서비스 중단을 일으킵니다. SSH 접속 주소·개인키는 JCloud 관리자에게 별도 전달받습니다.

## 2. 신규 설치 및 재현 (이미 구성된 서버는 건너뜀)

JCloud에서 해당 인스턴스를 생성하고 SSH 접근 권한과 HTTP/HTTPS 포트 매핑을 확인합니다. 저장소 접근에는 읽기 전용 GitHub Deploy Key를 권장합니다. 개인 키는 업로드하거나 커밋하지 않습니다.

```bash
sudo apt update
sudo apt install -y git python3-venv nginx dcm2niix certbot dnsutils
cd ~
git clone git@github.com:Hyusicul/NeuroScope.git
cd ~/NeuroScope
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install pytest
.venv/bin/python -m pip check
```

기존 승인된 Firebase 설정을 보안 채널로 전달받아 `.streamlit/secrets.toml`과 `serviceAccountKey.json`을 배치합니다. 신규 빈 Firestore 프로젝트에서의 설정은 README를 참조합니다. 기존 데이터의 재사용 시 같은 Firebase 프로젝트인지 확인합니다.

```bash
chmod 700 ~/NeuroScope
mkdir -p .streamlit
chmod 700 .streamlit
chmod 600 .streamlit/secrets.toml serviceAccountKey.json
```

### 메모리와 AI 환경

```bash
free -h
swapon --show
df -h .
```

현재 서버에는 Swap 4 GiB가 이미 구성되어 있습니다. 새 서버에 Swap이 없는 경우에만 디스크 여유를 확인한 뒤 `sudo fallocate -l 4G /swapfile`, `sudo chmod 600 /swapfile`, `sudo mkswap /swapfile`, `sudo swapon /swapfile`을 실행하고 `/etc/fstab`에 `/swapfile none swap sw 0 0`을 한 번만 등록합니다. 기존 Swap 파일에 `mkswap`을 다시 실행하면 안 됩니다.

웹과 별도 환경에 AI를 설치합니다. 아래는 기존 서버에서 사용한 uv 방식입니다.

```bash
cd ~/NeuroScope
.venv/bin/python -m pip install uv
.venv/bin/uv python install 3.11
.venv/bin/uv venv --python 3.11 ~/.venv-synthseg
.venv/bin/uv pip install --python ~/.venv-synthseg/bin/python -r requirements-ai.txt
mkdir -p ~/tools
git clone --depth 1 https://github.com/BBillot/SynthSeg.git ~/tools/SynthSeg
~/.venv-synthseg/bin/python -c 'import tensorflow, numpy; print(tensorflow.__version__, numpy.__version__)'
ls -lh ~/tools/SynthSeg/models/synthseg_1.0.h5
dcm2niix -h
```

기존 폴더가 있다면 clone 또는 환경 재생성 대신 상태를 확인합니다. SynthSeg의 재현 방법과 저메모리 설정은 [AI 가이드](ai-setup.md)를 참조합니다. 4.6 GiB·14초는 팀원의 Apple M4 측정값으로 JCloud의 실측값이 아닙니다. JCloud에서는 동일 공개 MRI의 직접 실행에서 4스레드가 실패하고 1스레드는 106.410초에 성공했습니다. 모델과 crop을 유지하며 서버 스레드 수만 1로 설정합니다.

### systemd 서비스 예시

`/etc/systemd/system/neuroscope.service`:

```ini
[Unit]
Description=NeuroScope PACS Web Service
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=ubuntu
Group=ubuntu
WorkingDirectory=/home/ubuntu/NeuroScope
Environment=PYTHONUNBUFFERED=1
Environment=SYNTHSEG_DIR=/home/ubuntu/tools/SynthSeg
Environment=SYNTHSEG_PYTHON=/home/ubuntu/.venv-synthseg/bin/python
Environment=SYNTHSEG_THREADS=1
Environment=DCM2NIIX=/usr/bin/dcm2niix
ExecStart=/home/ubuntu/NeuroScope/.venv/bin/python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true --browser.gatherUsageStats false
Restart=on-failure
RestartSec=5
UMask=0077

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now neuroscope
curl -fsS http://127.0.0.1:8501/_stcore/health
```

기존 서버는 아래 drop-in 방식으로 적용했습니다. 이미 설정된 서버에서는 재설정할 필요가 없습니다. 신규 적용 시 AI 분석을 중단하고 실행합니다.

```bash
sudo mkdir -p /etc/systemd/system/neuroscope.service.d
printf '[Service]\nEnvironment=SYNTHSEG_THREADS=1\n' | sudo tee /etc/systemd/system/neuroscope.service.d/synthseg-threads.conf
sudo systemctl daemon-reload
sudo systemctl restart neuroscope
systemctl show neuroscope -p Environment --value | tr ' ' '\n' | grep '^SYNTHSEG_THREADS='
```

### DNS 및 Nginx

DuckDNS 도메인의 A 레코드를 JCloud 외부 매핑 IP로 설정합니다. 일반 인터넷의 80/443 포트가 VM으로 직접 연결되지 않는 환경에서는 Certbot DNS-01 인증을 사용합니다. 토큰과 TXT 인증값을 혼동하지 말고, 토큰은 비밀로 관리합니다. 기존 인증서가 있다면 재발급할 필요가 없습니다.

```bash
sudo certbot certificates
```

새 인증서가 필요한 경우:

```bash
sudo certbot certonly --manual --preferred-challenges dns -d neuroscope-jbnu.duckdns.org
```

Certbot이 제공하는 TXT 값을 DuckDNS의 TXT 업데이트 API에 등록하고 `dig +short TXT _acme-challenge.neuroscope-jbnu.duckdns.org`에서 일치하는지 확인한 다음 인증을 계속합니다. API 문서: <https://www.duckdns.org/spec>. 토큰을 URL 기록, 셸 명령 히스토리, 보고서 등에 남기지 않습니다.

기존 `/etc/nginx/sites-available/neuroscope`를 백업한 뒤 신규 설정 시 다음 예시를 참고합니다.

```nginx
map $http_upgrade $neuroscope_connection {
    default upgrade;
    '' close;
}
server {
    listen 80;
    server_name neuroscope-jbnu.duckdns.org;
    return 301 https://neuroscope-jbnu.duckdns.org:33206$request_uri;
}
server {
    listen 443 ssl;
    server_name neuroscope-jbnu.duckdns.org;
    ssl_certificate /etc/letsencrypt/live/neuroscope-jbnu.duckdns.org/fullchain.pem;
    ssl_certificate_key /etc/letsencrypt/live/neuroscope-jbnu.duckdns.org/privkey.pem;
    ssl_protocols TLSv1.2 TLSv1.3;
    client_max_body_size 300M;
    location / {
        proxy_pass http://127.0.0.1:8501;
        proxy_http_version 1.1;
        proxy_set_header Host $http_host;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection $neuroscope_connection;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto https;
        proxy_set_header X-Forwarded-Port 33206;
        proxy_read_timeout 3600s;
        proxy_send_timeout 3600s;
        proxy_buffering off;
    }
}
```

새 서버에서만 해당 설정을 sites-enabled에 연결하고 충돌하는 기본 사이트를 비활성화합니다. 기존 서비스를 운영하는 서버에서는 설정을 임의로 덮어쓰지 않습니다.

```bash
sudo nginx -t
sudo systemctl enable --now nginx
sudo systemctl reload nginx
systemctl is-active neuroscope nginx
```

수동 DNS-01 인증서는 자동 갱신이 보장되지 않습니다. `certbot certificates`로 만료일을 확인하고 갱신용 인증 hook을 안전하게 설정하거나 만료 전에 수동 갱신합니다. 갱신 후 `sudo nginx -t && sudo systemctl reload nginx`로 새 인증서를 반영합니다.

## 3. 최종 main 배포 (기존 서버)

팀원에게 점검 시간을 알리고 AI 분석·영상 등록·판독 변경 작업을 중단시킨 뒤 진행합니다. 현재 배포는 detached HEAD의 기능 확인용 커밋일 수 있으므로 `git pull`만 실행하지 않습니다. 디스크 백업 여유와 Firestore 백업 정책을 먼저 확인합니다. 데이터가 커졌다면 별도 안전한 저장소에 백업합니다.

```bash
cd ~/NeuroScope
git status --short
git log -1 --oneline
df -h .
du -sh data
systemctl is-active neuroscope nginx
```

Git 작업 트리에 변경이 있으면 중단하고 원인을 확인합니다. `git clean`, `git reset --hard`, `rm -rf data`는 사용하지 않습니다. 아래 명령은 작업 트리가 깨끗하고 충분한 디스크 공간이 있을 때만 실행합니다. 실패 시 다음 단계로 넘어가지 않습니다.

```bash
sudo systemctl stop neuroscope
umask 077
backup="$HOME/neuroscope-backups/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$backup"
git rev-parse HEAD > "$backup/previous-sha.txt"
.venv/bin/python -m pip freeze > "$backup/web-packages.txt"
tar -czf "$backup/data.tar.gz" data
tar -tzf "$backup/data.tar.gz" >/dev/null
find data/dicom -type f -exec sha256sum {} + > "$backup/dicom-before.sha256"
test -s "$backup/dicom-before.sha256"
printf '%s\n' "$backup"
```

백업에 DICOM·AI 파일이 포함되므로 접근 권한을 제한하고 GitHub에 올리지 않습니다. 이 백업은 Firestore 데이터베이스 백업을 대체하지 않습니다. Firebase 자격증명은 별도 보안 백업으로 관리합니다.

```bash
git fetch origin main
git switch --detach origin/main
git rev-parse HEAD
git rev-parse origin/main
.venv/bin/python -m pip install --no-cache-dir -r requirements.txt
.venv/bin/python -m pip install pytest
.venv/bin/python -m pip check
.venv/bin/python -m pytest tests -q
```

HEAD와 origin/main이 같은지 확인하고 테스트가 통과한 경우에만 재시작합니다. 새 커밋에서 `requirements-ai.txt`가 변경되었다면 AI 환경도 별도 점검합니다.

```bash
sudo systemctl start neuroscope
systemctl is-active neuroscope nginx
curl -fsS http://127.0.0.1:8501/_stcore/health
git log -1 --oneline
sha256sum --quiet -c "$backup/dicom-before.sha256" && echo "DICOM INTEGRITY PASS"
systemctl show neuroscope -p Environment --value | tr ' ' '\n' | grep '^SYNTHSEG_THREADS='
```

외부 브라우저에서 HTTPS 주소에 접속하고 실제 로그인 및 기능을 확인합니다. `active`는 프로세스 상태일 뿐 전체 기능 성공을 뜻하지 않습니다.

## 4. 문제 발생 시 복구

로그 확인:

```bash
sudo journalctl -u neuroscope -n 100 --no-pager
sudo journalctl -u nginx -n 50 --no-pager
sudo nginx -t
free -h
swapon --show
df -h .
```

코드 롤백은 마지막 정상 SHA와 백업 경로를 확인한 뒤 진행합니다. 데이터와 Firestore를 무조건 이전 상태로 덮어쓰지 않습니다. 운영 데이터에 스키마 변경이 있다면 팀원과 복구 계획을 먼저 협의합니다.

```bash
cd ~/NeuroScope
# 아래 값은 3절에서 출력한 실제 백업 디렉터리로 변경
backup="$HOME/neuroscope-backups/REPLACE_WITH_BACKUP_TIMESTAMP"
sudo systemctl stop neuroscope
git switch --detach "$(cat "$backup/previous-sha.txt")"
.venv/bin/python -m pip install --no-cache-dir -r requirements.txt
.venv/bin/python -m pip check
sudo systemctl start neuroscope
curl -fsS http://127.0.0.1:8501/_stcore/health
```

필요시 저장한 `web-packages.txt`를 참고해 기존 의존성을 복원합니다. AI 환경과 Nginx, 인증서 설정은 별도 변경하지 않았다면 유지합니다. 원본 손실이 발생한 경우에만 백업을 별도 경로로 풀어 해시 및 Firestore 메타데이터와 비교한 뒤 복구합니다.

AI 분석 도중 서비스가 비정상 종료되면 `data/ai/.analysis.lock`이 남을 수 있습니다. 잠금은 최대 30분 동안 실행을 막을 수 있습니다. 실제 분석이 진행 중인 잠금을 삭제하면 안 됩니다. 팀원 작업 중단을 확인하고 서비스를 정지한 뒤 `pgrep -af '[S]ynthSeg_predict.py'` 등으로 관련 분석 프로세스가 없는지 확인한 경우에만 남은 잠금 파일을 삭제하고 서비스를 시작합니다.

## 5. 영구 저장 및 최종 시연 검증

서비스 재시작 전후 DICOM 파일의 SHA-256을 비교합니다. 다른 사용자의 업로드를 중단한 상태에서 수행해야 합니다. VM 재부팅 자체의 영속성을 확인하려면 서비스 재시작 검증과 별도로 JCloud 재부팅 후 같은 명령을 실행합니다.

```bash
cd ~/NeuroScope
umask 077
mkdir -p ~/neuroscope-backups
find data/dicom -type f -name '*.dcm' -print0 | sort -z | xargs -0 -r sha256sum > ~/neuroscope-backups/dicom-before.sha256
sudo systemctl restart neuroscope
find data/dicom -type f -name '*.dcm' -print0 | sort -z | xargs -0 -r sha256sum > ~/neuroscope-backups/dicom-after.sha256
cmp ~/neuroscope-backups/dicom-before.sha256 ~/neuroscope-backups/dicom-after.sha256
systemctl is-active neuroscope nginx
```

파일이 실제로 존재하고 목록이 비어 있지 않은지 확인합니다. `cmp`가 일치하더라도 외부 뷰어에서 재조회해야 완료입니다.

웹 AI 최종 검증은 공개 T1 MRI 한 세트로 시작합니다. SSH 직접 추론 성공은 확인했으나 웹 실행·저장·표시 검증을 대체하지 않습니다. 분석 중 별도 SSH 창에서 `free -h`, `vmstat 1`, `top`을 사용하여 메모리·Swap·CPU 변화를 관찰합니다. 동시 실행을 피하고 실제 추론 시간, 성공·실패, 실행 설정, 결과 표시 여부를 기록합니다. 정밀한 최대 메모리 측정이 필요하면 프로세스 트리 또는 cgroup을 포함한 계측을 별도로 수행합니다.

| 항목 | 최종 결과 기록 |
|---|---|
| 기능 코드 병합 main / 마지막 확인 JCloud SHA | `421c6f1` / `8f9bbd2` (문서 갱신 시점; 최종 재배포 후 재확인) |
| 전체 자동 테스트 | Windows #31·#32 통합 365 passed, 경고 1개 (10.09초) |
| registrar 영상 등록 및 점검 | 미검증 |
| 배정 reviewer 조회·판독 / 미배정 접근 차단 | 미검증 |
| manager 배정·확정 | 미검증 |
| 영상처리 및 ROI 재현 | 미검증 |
| 공개 MRI AI 추론 시간·메모리·Swap | SSH 직접: 4스레드 실패 18.952초 / 1스레드 성공 106.410초; 웹 실행 및 최대 메모리·Swap 미검증 |
| 제출 전 AI 수치 비공개 / 제출 후 공개 | 미검증 |
| 이전 검사 비교 | 미검증 |
| 검토 이력 및 AI 기록 | 미검증 |
| 서비스 및 VM 재시작 후 DICOM 동일성 | 16:31 VM 재부팅 후 939장 PASS, 19:50 #30 배포 후 1,407장 PASS; 최종 재배포 후 재확인 |
| 외부 HTTPS·인증서 만료 | 최종 재확인 필요 |

시연용 가상 MRI와 공개 원본 MRI만 사용합니다. ADNI 원본 또는 개인별 결과를 JCloud에 임의 업로드하지 않습니다. 최종 검증 후 [Issue #10](https://github.com/Hyusicul/NeuroScope/issues/10)에 실제 결과를 남깁니다.
