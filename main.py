"""Mini NPU Simulator

MAC(Multiply-Accumulate) 연산으로 십자가(Cross)와 X 패턴을 판별하는 시뮬레이터.
외부 라이브러리를 사용하지 않고 표준 라이브러리(json, time)와 반복문만 사용한다.
"""

import json
import os
import time

# ---------------------------------------------------------------
# 전역 상수
# ---------------------------------------------------------------
EPSILON = 1e-9          # 점수 비교 허용 오차 (동점 판단 기준)
                         # 근거: 점수 규모(대략 수~수십)에 비해 충분히 작고,
                         # 배정밀도 부동소수점 오차(약 1e-16)보다는 훨씬 크다.
                         # 점수 스케일이 매우 커지는 경우(예: 필터 값이 수천 단위)에는
                         # 절대오차 대신 상대오차 방식(EPSILON_RELATIVE, 아래 함수 참고)을
                         # 함께 검토한다.
EPSILON_RELATIVE = 1e-6  # 점수 스케일이 클 때 사용하는 상대오차 비율 (참고용, 기본값 아님)
REPEAT_COUNT = 10       # 성능 측정 반복 횟수
WARMUP_COUNT = 2        # 측정 전 워밍업(예열) 반복 횟수. JIT/캐시/시계 해상도 편차를 줄인다.
DATA_FILE_NAME = 'data.json'
RESULT_SUMMARY_FILE = 'result_summary.json'  # 모드 2 결과를 구조화된 형태로 저장하는 파일
PERF_SIZES = (3, 5, 13, 25)
DEBUG_MAC = False        # True로 바꾸면 MAC 연산의 위치별 곱셈/누적 과정을 콘솔에 출력한다.

LABEL_CROSS = 'Cross'
LABEL_X = 'X'
LABEL_UNDECIDED = 'UNDECIDED'

CROSS_ALIASES = ('+', 'cross', 'plus', '십자가')
X_ALIASES = ('x', 'ex', '엑스')

# ---------------------------------------------------------------
# 입력/오류 안내 문구 (한 곳에서 관리 -> 문구 변경/다국어화 시 이 부분만 수정)
# ---------------------------------------------------------------
MSG_INPUT_PROMPT = '%s (%d줄 입력, 공백 구분)'
MSG_INPUT_FORMAT_ERROR = '입력 형식 오류: 각 줄에 %d개의 숫자를 공백으로 구분해 입력하세요.'
MSG_INPUT_COUNT_ERROR = '  -> 입력한 값의 개수: %d개'
MSG_INPUT_NUMBER_ERROR = '  -> 숫자로 바꿀 수 없는 값이 있습니다: %s'
MSG_RETRY_PROMPT = '다시 입력해 주세요.\n'
MSG_SQUARE_ERROR = '입력 오류: %s'
MSG_MODE_SELECT_INVALID = '1 또는 2 중에서 선택하세요.'


# ---------------------------------------------------------------
# 1. 데이터 구조
# ---------------------------------------------------------------
class Matrix:
    """n x n 크기의 2차원 숫자 배열을 저장하는 최소 데이터 구조."""

    def __init__(self, size, fill=0.0):
        if size <= 0:
            raise ValueError('행렬 크기는 1 이상이어야 한다.')
        self.size = size
        self.rows = [[float(fill) for _ in range(size)] for _ in range(size)]

    @classmethod
    def from_rows(cls, rows):
        """2차원 리스트로부터 Matrix를 만든다. 정사각형이 아니면 ValueError."""
        if not isinstance(rows, list) or len(rows) == 0:
            raise ValueError('2차원 배열이 아니다.')

        size = len(rows)
        matrix = cls(size)
        for r in range(size):
            row = rows[r]
            if not isinstance(row, list):
                raise ValueError('각 행은 리스트여야 한다.')
            if len(row) != size:
                raise ValueError(
                    '정사각형이 아니다: %d행의 열 개수가 %d개 (기대: %d개)'
                    % (r + 1, len(row), size)
                )
            for c in range(size):
                matrix.set(r, c, float(row[c]))
        return matrix

    def get(self, row, col):
        """특정 위치의 값을 읽어온다."""
        return self.rows[row][col]

    def set(self, row, col, value):
        """특정 위치에 값을 저장한다."""
        self.rows[row][col] = float(value)

    def to_text(self):
        """행렬을 사람이 읽을 수 있는 문자열로 변환한다."""
        lines = []
        for row in self.rows:
            lines.append(' '.join(format_number(value) for value in row))
        return '\n'.join(lines)


# ---------------------------------------------------------------
# 2. 공통 유틸리티
# ---------------------------------------------------------------
def format_number(value):
    """정수형 실수는 짧게, 소수는 길게 출력해 부동소수점 오차를 드러낸다."""
    if value == int(value):
        return '%.1f' % value
    return '%.16f' % value


def normalize_label(raw_label, context=''):
    """어떤 표기로 들어오든 표준 라벨(Cross, X)로 바꾼다.
    실패(None) 시 원인을 파악하기 쉽도록 어떤 값이 어디(context)에서
    정규화에 실패했는지 콘솔에 경고를 남긴다(로그 레벨 성격의 출력).
    정책: 정규화 실패 값은 항상 None으로 처리되며, 이를 호출한 쪽에서는
    해당 케이스를 반드시 FAIL로 기록해야 한다(판정을 임의로 추정하지 않음).
    """
    if raw_label is None:
        if context:
            print('[WARN][normalize_label] %s: 라벨 값이 없습니다(None) -> 정규화 실패' % context)
        return None

    text = str(raw_label).strip().lower()
    if text in CROSS_ALIASES:
        return LABEL_CROSS
    if text in X_ALIASES:
        return LABEL_X

    if context:
        print('[WARN][normalize_label] %s: 알 수 없는 라벨 "%s" -> 정규화 실패(None)'
              % (context, raw_label))
    return None


def extract_size_from_key(key):
    """'size_13' -> 13, 'size_13_2' -> 13. 실패하면 None."""
    parts = str(key).split('_')
    if len(parts) < 2 or parts[0] != 'size':
        return None
    if not parts[1].isdigit():
        return None
    return int(parts[1])


# ---------------------------------------------------------------
# 3. MAC 연산 (외부 라이브러리 금지, 반복문 직접 구현)
# ---------------------------------------------------------------
def mac_operation(pattern, filter_matrix, debug=False):
    """같은 위치끼리 곱하고(Multiply) 모두 누적해서 더한다(Accumulate).

    debug=True(또는 전역 DEBUG_MAC=True)이면 위치별 곱셈과 누적 중간값을
    콘솔에 출력한다. 채점/실행 흐름에는 영향을 주지 않는 선택적 기능이다.
    """
    size = pattern.size
    score = 0.0
    show_debug = debug or DEBUG_MAC
    for row in range(size):
        for col in range(size):
            term = pattern.get(row, col) * filter_matrix.get(row, col)
            score += term
            if show_debug:
                print('  [MAC] (%d,%d): %.1f x %.1f = %.1f | 누적 = %s'
                      % (row, col, pattern.get(row, col), filter_matrix.get(row, col),
                         term, format_number(score)))
    return score


def measure_mac_stats(pattern, filter_matrix, repeat=REPEAT_COUNT, warmup=WARMUP_COUNT):
    """MAC 연산 함수 호출 구간만 반복 측정해 평균/최소/최대/표준편차(ms)를 돌려준다.

    - warmup 횟수만큼 먼저 실행해(측정에 포함하지 않음) 첫 호출 시 발생하는
      캐시/시스템 부하 편차를 줄인다.
    - 표준편차는 외부 라이브러리 없이 직접 계산한다(모표준편차 기준).
    """
    for _ in range(warmup):
        mac_operation(pattern, filter_matrix)

    samples_ms = []
    for _ in range(repeat):
        started = time.perf_counter()
        mac_operation(pattern, filter_matrix)
        ended = time.perf_counter()
        samples_ms.append((ended - started) * 1000.0)

    average_ms = sum(samples_ms) / len(samples_ms)
    variance = sum((value - average_ms) ** 2 for value in samples_ms) / len(samples_ms)
    stdev_ms = variance ** 0.5

    return {
        'average_ms': average_ms,
        'min_ms': min(samples_ms),
        'max_ms': max(samples_ms),
        'stdev_ms': stdev_ms,
    }


def measure_mac_time(pattern, filter_matrix, repeat=REPEAT_COUNT):
    """평균 시간(ms)만 필요한 기존 호출부와의 호환을 위한 축약 함수."""
    return measure_mac_stats(pattern, filter_matrix, repeat=repeat)['average_ms']


def compare_scores(score_a, score_b):
    """허용오차(epsilon) 기반 비교. 1이면 A 우세, -1이면 B 우세, 0이면 동점."""
    if abs(score_a - score_b) < EPSILON:
        return 0
    if score_a > score_b:
        return 1
    return -1


def format_verdict_line(score_a, score_b, label_a, label_b, undecided_text):
    """모드 1/모드 2에서 동일한 형식으로 판정 결과 한 줄을 만든다(출력 형식 통일).

    동점(UNDECIDED)일 때는 근거(점수 차이 vs epsilon)를 항상 함께 보여줘
    '왜' 판정 불가인지 바로 알 수 있게 한다.
    """
    diff = abs(score_a - score_b)
    compared = compare_scores(score_a, score_b)
    if compared > 0:
        return label_a, '판정: %s' % label_a
    if compared < 0:
        return label_b, '판정: %s' % label_b
    reason = '판정: %s (근거: |점수차이| = %s < EPSILON = %g)' % (
        undecided_text, format_number(diff), EPSILON
    )
    return undecided_text, reason


# ---------------------------------------------------------------
# 4. 패턴 생성기 (보너스 과제 2)
# ---------------------------------------------------------------
def generate_cross(size):
    """N x N 십자가 패턴을 만든다 (가운데 행 + 가운데 열)."""
    matrix = Matrix(size)
    middle = size // 2
    for index in range(size):
        matrix.set(middle, index, 1.0)
        matrix.set(index, middle, 1.0)
    return matrix


def generate_x(size):
    """N x N X 패턴을 만든다 (두 대각선)."""
    matrix = Matrix(size)
    for index in range(size):
        matrix.set(index, index, 1.0)
        matrix.set(index, size - 1 - index, 1.0)
    return matrix


# ---------------------------------------------------------------
# 5. 모드 1 : 사용자 입력 (3x3)
# ---------------------------------------------------------------
def input_matrix(title, size=3):
    """size 줄을 입력받아 Matrix로 만든다. 형식이 틀리면 다시 입력받는다."""
    guide = MSG_INPUT_FORMAT_ERROR % size

    while True:
        print(MSG_INPUT_PROMPT % (title, size))
        rows = []
        valid = True

        for _ in range(size):
            line = input()
            tokens = line.split()

            if len(tokens) != size:
                print(guide)
                print(MSG_INPUT_COUNT_ERROR % len(tokens))
                valid = False
                break

            try:
                rows.append([float(token) for token in tokens])
            except ValueError:
                print(guide)
                print(MSG_INPUT_NUMBER_ERROR % line.strip())
                valid = False
                break

        if not valid:
            print(MSG_RETRY_PROMPT)
            continue

        try:
            return Matrix.from_rows(rows)
        except ValueError as error:
            print(MSG_SQUARE_ERROR % error)
            print(MSG_RETRY_PROMPT)


def run_user_input_mode():
    """필터 A, B 입력 -> 저장 확인 -> 패턴 입력 -> MAC -> 판정 -> 성능 분석."""
    print()
    print('#----------------------------------------')
    print('# [1] 필터 입력')
    print('#----------------------------------------')
    filter_a = input_matrix('필터 A')
    print()
    filter_b = input_matrix('필터 B')

    print()
    print('[저장 확인] 필터 A')
    print(filter_a.to_text())
    print('[저장 확인] 필터 B')
    print(filter_b.to_text())

    print()
    print('#----------------------------------------')
    print('# [2] 패턴 입력')
    print('#----------------------------------------')
    pattern = input_matrix('패턴')

    print()
    print('[저장 확인] 패턴')
    print(pattern.to_text())

    score_a = mac_operation(pattern, filter_a)
    score_b = mac_operation(pattern, filter_b)
    stats_a = measure_mac_stats(pattern, filter_a)
    stats_b = measure_mac_stats(pattern, filter_b)
    average_time = (stats_a['average_ms'] + stats_b['average_ms']) / 2.0

    verdict, verdict_line = format_verdict_line(
        score_a, score_b, 'A', 'B', undecided_text='판정 불가'
    )

    print()
    print('#----------------------------------------')
    print('# [3] MAC 결과')
    print('#----------------------------------------')
    print('A 점수: %s' % format_number(score_a))
    print('B 점수: %s' % format_number(score_b))
    print('연산 시간(평균/%d회): %.3f ms (min %.3f / max %.3f / stdev %.3f, 워밍업 %d회 별도)'
          % (REPEAT_COUNT, average_time, min(stats_a['min_ms'], stats_b['min_ms']),
             max(stats_a['max_ms'], stats_b['max_ms']),
             (stats_a['stdev_ms'] + stats_b['stdev_ms']) / 2.0, WARMUP_COUNT))
    print(verdict_line)

    print()
    print('#----------------------------------------')
    print('# [4] 성능 분석 (3x3, 평균/%d회)' % REPEAT_COUNT)
    print('#----------------------------------------')
    print_performance_table({3: (pattern, filter_a)}, sizes=(3,))


# ---------------------------------------------------------------
# 6. 모드 2 : data.json 분석
# ---------------------------------------------------------------
def load_json_file(file_name=DATA_FILE_NAME):
    """data.json을 읽는다. 없거나 깨졌으면 None과 사유를 함께 돌려준다."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), file_name)
    if not os.path.exists(path):
        return None, '%s 파일을 찾을 수 없습니다. (경로: %s)' % (file_name, path)

    try:
        with open(path, 'r', encoding='utf-8') as file_object:
            return json.load(file_object), None
    except json.JSONDecodeError as error:
        return None, 'JSON 형식 오류: %s' % error
    except OSError as error:
        return None, '파일 읽기 오류: %s' % error


def save_result_summary(summary_payload, file_name=RESULT_SUMMARY_FILE):
    """모드 2 결과 요약을 JSON 파일로 저장한다(구조화된 로그, CSV 대체 용도).

    실패해도 프로그램은 계속 동작해야 하므로 예외를 잡아 None을 돌려준다.
    """
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), file_name)
    try:
        with open(path, 'w', encoding='utf-8') as file_object:
            json.dump(summary_payload, file_object, ensure_ascii=False, indent=2)
        return path
    except OSError:
        return None


def build_filter_table(raw_filters):
    """{'size_5': {'cross': [[..]], 'x': [[..]]}} -> {5: {'Cross': Matrix, 'X': Matrix}}"""
    filter_table = {}
    load_messages = []

    if not isinstance(raw_filters, dict):
        return filter_table, ['filters 항목이 없거나 형식이 올바르지 않습니다.']

    for size_key in sorted(raw_filters.keys()):
        size = extract_size_from_key(size_key)
        if size is None:
            load_messages.append('x %s : 키 형식을 해석할 수 없어 건너뜁니다.' % size_key)
            continue

        entry = raw_filters[size_key]
        if not isinstance(entry, dict):
            load_messages.append('x %s : 필터 항목이 사전(dict) 형식이 아닙니다.' % size_key)
            continue

        normalized = {}
        for label_key in entry:
            label = normalize_label(label_key, context='filters.%s' % size_key)
            if label is None:
                load_messages.append(
                    'x %s : 알 수 없는 라벨 키 "%s" 무시' % (size_key, label_key)
                )
                continue
            try:
                normalized[label] = Matrix.from_rows(entry[label_key])
            except (ValueError, TypeError) as error:
                load_messages.append('x %s(%s) : %s' % (size_key, label_key, error))

        if LABEL_CROSS in normalized and LABEL_X in normalized:
            filter_table[size] = normalized
            load_messages.append('v %-8s 필터 로드 완료 (Cross, X)' % size_key)
        else:
            load_messages.append('x %s : Cross/X 필터가 모두 있어야 합니다.' % size_key)

    return filter_table, load_messages


def evaluate_case(case_key, case_value, filter_table):
    """한 케이스를 판정한다. 결과 사전을 돌려주며 절대 예외로 종료하지 않는다.

    result['schema_error']가 True이면 "MAC 연산 자체를 수행할 수 없었던" 스키마/데이터
    문제(키 파싱 실패, 크기 불일치, 필터 없음 등)이고, False이면 MAC 연산은 정상
    수행되었지만 판정이 expected와 달랐던(로직/수치 비교) 문제다. 두 원인을 분리해
    집계하면 실패 원인을 더 빠르게 좁힐 수 있다.
    """
    result = {
        'key': case_key,
        'cross_score': None,
        'x_score': None,
        'verdict': None,
        'expected': None,
        'passed': False,
        'reason': '',
        'schema_error': False,
    }

    size = extract_size_from_key(case_key)
    if size is None:
        result['reason'] = '키에서 크기(N)를 추출할 수 없음'
        result['schema_error'] = True
        return result

    if not isinstance(case_value, dict):
        result['reason'] = '패턴 항목이 사전(dict) 형식이 아님'
        result['schema_error'] = True
        return result

    expected = normalize_label(case_value.get('expected'), context='patterns.%s.expected' % case_key)
    result['expected'] = expected
    if expected is None:
        result['reason'] = '알 수 없는 expected 값: %r' % case_value.get('expected')
        result['schema_error'] = True
        return result

    try:
        pattern = Matrix.from_rows(case_value.get('input'))
    except (ValueError, TypeError) as error:
        result['reason'] = '패턴 배열 오류: %s' % error
        result['schema_error'] = True
        return result

    if size not in filter_table:
        result['reason'] = 'size_%d 필터가 없음' % size
        result['schema_error'] = True
        return result

    if pattern.size != size:
        result['reason'] = ('크기 불일치: 키는 size_%d 인데 input은 %dx%d'
                            % (size, pattern.size, pattern.size))
        result['schema_error'] = True
        return result

    filters = filter_table[size]
    if filters[LABEL_CROSS].size != pattern.size:
        result['reason'] = ('크기 불일치: 필터 %dx%d vs 패턴 %dx%d'
                            % (filters[LABEL_CROSS].size, filters[LABEL_CROSS].size,
                               pattern.size, pattern.size))
        result['schema_error'] = True
        return result

    cross_score = mac_operation(pattern, filters[LABEL_CROSS])
    x_score = mac_operation(pattern, filters[LABEL_X])
    result['cross_score'] = cross_score
    result['x_score'] = x_score

    verdict, _line = format_verdict_line(
        cross_score, x_score, LABEL_CROSS, LABEL_X, undecided_text=LABEL_UNDECIDED
    )

    result['verdict'] = verdict
    result['passed'] = (verdict == expected)
    if not result['passed']:
        if verdict == LABEL_UNDECIDED:
            diff = abs(cross_score - x_score)
            result['reason'] = ('동점(UNDECIDED) 처리 규칙에 따라 FAIL '
                                 '(|Cross-X| = %s < EPSILON = %g)' % (format_number(diff), EPSILON))
        else:
            result['reason'] = '판정(%s)과 expected(%s) 불일치' % (verdict, expected)
    return result


def run_json_mode():
    """data.json을 읽어 일괄 판정하고 성능 분석과 결과 요약을 출력한다."""
    data, error_message = load_json_file()
    if data is None:
        print()
        print('[오류] %s' % error_message)
        print('main.py와 같은 폴더에 data.json을 두고 다시 실행하세요.')
        return

    print()
    print('#----------------------------------------')
    print('# [1] 필터 로드')
    print('#----------------------------------------')
    filter_table, load_messages = build_filter_table(data.get('filters'))
    for message in load_messages:
        print(message)

    print()
    print('#----------------------------------------')
    print('# [2] 패턴 분석 (라벨 정규화 적용)')
    print('#----------------------------------------')

    raw_patterns = data.get('patterns')
    results = []
    if not isinstance(raw_patterns, dict):
        print('patterns 항목이 없거나 형식이 올바르지 않습니다.')
    else:
        for case_key in sorted(raw_patterns.keys()):
            result = evaluate_case(case_key, raw_patterns[case_key], filter_table)
            results.append(result)
            print('--- %s ---' % case_key)
            if result['cross_score'] is None:
                print('판정: FAIL(스키마) | 사유: %s' % result['reason'])
                continue
            print('Cross 점수: %s' % format_number(result['cross_score']))
            print('X 점수: %s' % format_number(result['x_score']))
            print('판정: %s | expected: %s | %s%s' % (
                result['verdict'],
                result['expected'],
                'PASS' if result['passed'] else 'FAIL',
                '' if result['passed'] else ' (%s)' % result['reason'],
            ))

    print()
    print('#----------------------------------------')
    print('# [3] 성능 분석 (평균/%d회)' % REPEAT_COUNT)
    print('#----------------------------------------')
    print_performance_table(build_performance_inputs(filter_table))

    print()
    print('#----------------------------------------')
    print('# [4] 결과 요약')
    print('#----------------------------------------')
    total = len(results)
    passed = sum(1 for item in results if item['passed'])
    failed = total - passed
    schema_failed = sum(1 for item in results if item['schema_error'])
    logic_failed = failed - schema_failed
    filter_warning_count = sum(1 for message in load_messages if message.startswith('x'))

    print('총 테스트: %d개' % total)
    print('통과: %d개' % passed)
    print('실패: %d개 (스키마/데이터 문제 %d개, 판정 불일치·동점 문제 %d개)'
          % (failed, schema_failed, logic_failed))
    print('필터 로드 경고(별도 집계, 총 테스트에는 미포함): %d건' % filter_warning_count)

    if failed > 0:
        print()
        print('실패 케이스:')
        for item in results:
            if not item['passed']:
                tag = '[스키마]' if item['schema_error'] else '[판정]'
                print('- %s %s: %s' % (tag, item['key'], item['reason']))

    summary_payload = {
        'total': total,
        'passed': passed,
        'failed': failed,
        'schema_failed': schema_failed,
        'logic_failed': logic_failed,
        'filter_warning_count': filter_warning_count,
        'results': results,
    }
    saved_path = save_result_summary(summary_payload)
    print()
    if saved_path:
        print('결과 요약을 파일로 저장했습니다: %s' % saved_path)
    else:
        print('[경고] 결과 요약 파일 저장에 실패했습니다.')


# ---------------------------------------------------------------
# 7. 성능 분석
# ---------------------------------------------------------------
def build_performance_inputs(filter_table):
    """크기별 (패턴, 필터) 쌍을 만든다. json 필터가 있으면 그것을 쓴다."""
    inputs = {}
    for size in PERF_SIZES:
        pattern = generate_cross(size)
        if size in filter_table:
            filter_matrix = filter_table[size][LABEL_CROSS]
        else:
            filter_matrix = generate_cross(size)
        inputs[size] = (pattern, filter_matrix)
    return inputs


def print_performance_table(inputs, sizes=PERF_SIZES):
    """크기(NxN) / 평균·최소·최대·표준편차 시간(ms) / 연산 횟수(N^2) /
    이론값(N^2) 대비 배율을 함께 출력한다.

    "시간배율"과 "연산배율"을 나란히 보여주면, 측정 시간이 실제로 N^2에
    비례해 증가하는지(O(N^2)) 눈으로 바로 비교할 수 있다.
    """
    header = '%-8s %-10s %-8s %-8s %-8s %-10s %-10s %s'
    print(header % ('크기', '평균(ms)', '최소', '최대', '표준편차', '연산횟수', '연산배율', '시간배율'))
    print('-' * 78)

    baseline_size = sizes[0] if sizes else None
    baseline_avg = None

    for size in sizes:
        if size not in inputs:
            continue
        pattern, filter_matrix = inputs[size]
        stats = measure_mac_stats(pattern, filter_matrix)
        ops = size * size

        if baseline_avg is None:
            baseline_avg = stats['average_ms'] if stats['average_ms'] > 0 else None
            baseline_ops = ops

        ops_ratio = (ops / baseline_ops) if baseline_ops else 0
        time_ratio_text = '-'
        if baseline_avg:
            time_ratio_text = '%.1fx' % (stats['average_ms'] / baseline_avg)

        row = '%-8s %-10.3f %-8.3f %-8.3f %-8.3f %-10d %-10s %s' % (
            '%dx%d' % (size, size),
            stats['average_ms'], stats['min_ms'], stats['max_ms'], stats['stdev_ms'],
            ops, '%.1fx' % ops_ratio, time_ratio_text,
        )
        print(row)


# ---------------------------------------------------------------
# 8. 실행 흐름
# ---------------------------------------------------------------
def select_mode():
    """모드를 고른다. 잘못 입력하면 다시 묻는다."""
    while True:
        print()
        print('[모드 선택]')
        print('1. 사용자 입력 (3x3)')
        print('2. data.json 분석')
        choice = input('선택: ').strip()
        if choice in ('1', '2'):
            return choice
        print(MSG_MODE_SELECT_INVALID)


def main():
    print('=== Mini NPU Simulator ===')
    choice = select_mode()
    if choice == '1':
        run_user_input_mode()
    else:
        run_json_mode()
    print()
    print('=== 종료 ===')


if __name__ == '__main__':
    main()
