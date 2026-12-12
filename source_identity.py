import re


def source_key(source):

    value = " ".join(str(source).split())

    if not value:
        raise ValueError("데이터 출처를 입력하세요.")

    normalized = value.casefold()

    # DOI 표준화
    doi_match = re.fullmatch(
        r"(?:doi:\s*|https?://(?:dx\.)?doi\.org/|zenodo\s+)?"
        r"(10\.\d{4,9}/\S+)",
        normalized
    )

    if doi_match:
        return f"doi:{doi_match.group(1)}"

    # Zenodo 레코드 번호 표준화
    zenodo_match = re.fullmatch(
        r"(?:zenodo\s*[: ]\s*|"
        r"https?://(?:www\.)?zenodo\.org/records?/)"
        r"(\d+)/?",
        normalized
    )

    if zenodo_match:

        record_id = zenodo_match.group(1)

        return f"doi:10.5281/zenodo.{record_id}"

    # 일반 URL은 경로의 대소문자를 유지
    if normalized.startswith(("http://", "https://")):
        return value

    # 일반 출처명
    return normalized


def resolve_source(source, existing_sources=()):

    key = source_key(source)

    matches = {
        existing
        for existing in existing_sources
        if existing and source_key(existing) == key
    }

    # 이미 저장된 문자열을 그대로 유지
    if source in matches:
        return source

    if len(matches) == 1:
        return next(iter(matches))

    # 기존에 서로 다른 표기로 등록된 데이터가 여러 개라면
    # 임의로 병합하지 않고 확인을 요청
    if len(matches) > 1:
        raise ValueError(
            "동일한 출처의 기존 등록 정보가 여러 개 있습니다. "
            "기존에 등록한 출처를 정확하게 입력하세요."
        )

    return key