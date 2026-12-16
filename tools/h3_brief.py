"""Conservative English hints for Korean character-design phrases in H3 Image.

The original text remains the prompt. Only contiguous modifier + noun groups
are translated, so a hue cannot jump across an unrelated part of the design.
"""
import re


def _terms(groups):
    return {word: english for english, variants in groups.items() for word in variants.split('|')}


_COLORS = _terms({
    'teal': '청록|틸', 'mint': '민트', 'turquoise': '터키옥|터콰이즈',
    'sky blue': '하늘|소라', 'blue': '파랑|파란|푸른|파란색|청색|블루',
    'navy': '남색|네이비|감색', 'indigo': '남청|인디고', 'sapphire': '사파이어',
    'black': '검정|검은|까만|흑색|블랙|칠흑', 'white': '흰|흰색|하얀|백색|화이트',
    'ivory': '아이보리|상아', 'cream': '크림', 'silver': '은색|은빛|실버|백은',
    'gray': '회색|잿빛|그레이', 'golden': '금색|금빛|골드|황금', 'amber': '호박',
    'yellow': '노랑|노란|노란색|옐로|옐로우', 'beige': '베이지',
    'brown': '갈색|갈빛|갈색빛|브라운', 'chestnut': '밤색', 'auburn': '적갈색',
    'red': '빨강|빨간|빨간색|붉은|적색|레드', 'burgundy': '버건디|와인',
    'pink': '분홍|분홍색|핑크', 'rose gold': '로즈골드', 'peach': '살구|복숭아|피치',
    'orange': '주황|오렌지', 'coral': '산호|코랄', 'purple': '보라|자주|퍼플',
    'lavender': '라벤더|연보라', 'lilac': '라일락', 'green': '초록|녹색|초록색|그린',
    'lime green': '연두', 'emerald': '에메랄드', 'olive': '올리브',
})
_MODIFIERS = _terms({
    'pastel': '파스텔|파스텔톤', 'pale': '연한|옅은|연', 'deep': '짙은|진한|진',
    'bright': '밝은', 'dark': '어두운', 'glossy': '윤기 나는|윤기나는',
    'sparkling': '반짝이는|빛나는', 'large': '큰|커다란', 'small': '작은',
    'left': '왼쪽|왼', 'right': '오른쪽|오른', 'long': '긴', 'short': '짧은',
    'straight': '곧은|일자', 'wavy': '웨이브|물결|웨이브가 있는', 'curly': '곱슬',
    'neatly styled': '단정하게 손질한|단정한', 'tousled': '헝클어진|자연스럽게 헝클어진',
    'layered': '레이어드|층을 낸', 'asymmetrical': '비대칭',
    'side-swept': '옆으로 넘긴', 'high': '높은', 'low': '낮은',
    'star-shaped': '별|별 모양', 'heart-shaped': '하트|하트 모양',
    'butterfly-shaped': '나비|나비 모양', 'crescent moon': '초승달',
    'floral': '꽃|꽃 모양', 'ribbed': '골지', 'striped': '줄무늬',
    'round': '둥근|동그란', 'knitted': '니트', 'oversized': '오버핏',
})
_FEATURES = _terms({
    'hair': '머리|머리카락|헤어', 'straight hair': '생머리', 'curly hair': '곱슬머리',
    'bob haircut': '단발|단발머리|단발 머리|단발 헤어', 'pixie cut': '숏컷|쇼트컷',
    'shoulder-length hair': '중단발|어깨 길이 머리', 'long hair': '장발',
    'ponytail': '포니테일|포니 테일', 'twin tails': '양갈래|트윈테일|양갈래 머리',
    'braided hair': '땋은 머리|땋은머리', 'hair bun': '올림머리|똥머리',
    'bangs': '앞머리', 'side bangs': '옆머리|사이드뱅', 'blunt bangs': '일자 앞머리|풀뱅',
    'blonde hair': '금발', 'silver hair': '은발', 'black hair': '흑발', 'white hair': '백발',
    'red hair': '적발', 'brown hair': '갈색머리|갈색 머리', 'hair highlights': '브릿지|브리지',
    'eyes': '눈|눈동자|홍채', 'eyelashes': '속눈썹', 'eyebrows': '눈썹',
    'cat ears': '고양이 귀|고양이귀', 'fox ears': '여우 귀|여우귀', 'rabbit ears': '토끼 귀|토끼귀',
    'hair clip': '머리핀|헤어핀|헤어 핀', 'hair bow': '리본 머리핀|리본핀',
    'headband': '머리띠|헤어밴드', 'ribbon': '리본', 'earrings': '귀걸이',
    'necklace': '목걸이', 'glasses': '안경|안경테', 'choker': '초커',
    'headphones': '헤드폰|헤드셋', 'beret': '베레모', 'hat': '모자',
    'turtleneck sweater': '터틀넥 니트|터틀넥 스웨터|터틀넥|목폴라|폴라티',
    'sweater': '스웨터|니트', 'cardigan': '가디건|카디건', 'hoodie': '후드티|후드 티',
    'shirt': '셔츠', 'T-shirt': '티셔츠|반팔티', 'blouse': '블라우스', 'jacket': '재킷|자켓',
    'dress': '원피스|드레스', 'suit': '정장', 'coat': '코트', 'scarf': '목도리|스카프',
    'adult woman': '성인 여성|여성', 'adult man': '성인 남성|남성',
})


def _choices(mapping):
    return '|'.join(map(re.escape, sorted(mapping, key=len, reverse=True)))


_FEATURE = re.compile(r'(' + _choices(_FEATURES) +
                      r')(?=$|[^가-힣]|(?:으로|처럼|이랑|하고|에는|의|이|인|을|를|와|과|에|은|는|도|로|만)(?![가-힣]))')
_COLOR = re.compile(r'(' + _choices(_COLORS) + r')(?:색|빛)?(?:의)?$')
_MODIFIER = re.compile(r'(' + _choices(_MODIFIERS) + r')(?:의)?$')
_UNCLEAR = re.compile(r'말고|제외|금지|없|아닌|아니|않|대신|빼고|또는|혹은|이나|거나|[/?]|\b(?:not|no|without|or)\b', re.I)


def english_hints(text):
    """Keep negations, ambiguous alternatives and non-Korean text verbatim."""
    hints = []
    for clause in re.split(r'[,.;!\n，。]', text):
        if _UNCLEAR.search(clause):
            continue
        prev = 0
        for feature in _FEATURE.finditer(clause):
            prefix = clause[prev:feature.start()].rstrip()
            prev = feature.end()
            words = [_FEATURES[feature[1]]]
            has_color = False
            for _ in range(5):
                token = _COLOR.search(prefix)
                if token:
                    if has_color:
                        words = []
                        break
                    word = _COLORS[token[1]]
                    has_color = True
                else:
                    token = _MODIFIER.search(prefix)
                    if not token:
                        break
                    if token[1] in ('연', '진') and not has_color:
                        break
                    word = _MODIFIERS[token[1]]
                words.insert(0, word)
                prefix = prefix[:token.start()].rstrip()
            if not words or len(words) == 1 and words[0] in ('hair', 'eyes', 'eyebrows', 'eyelashes'):
                continue
            hints.append(' '.join(words))
    return list(dict.fromkeys(hints))
