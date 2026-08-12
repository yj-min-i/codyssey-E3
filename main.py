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
REPEAT_COUNT = 10       # 성능 측정 반복 횟수
DATA_FILE_NAME = 'data.json'
PERF_SIZES = (3, 5, 13, 25)

LABEL_CROSS = 'Cross'
LABEL_X = 'X'
LABEL_UNDECIDED = 'UNDECIDED'

CROSS_ALIASES = ('+', 'cross', 'plus', '십자가')
X_ALIASES = ('x', 'ex', '엑스')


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


def normalize_label(raw_label):
    """어떤 표기로 들어오든 표준 라벨(Cross, X)로 바꾼다. 모르면 None."""
    if raw_label is None:
        return None

    text = str(raw_label).strip().lower()
    if text in CROSS_ALIASES:
        return LABEL_CROSS
    if text in X_ALIASES:
        return LABEL_X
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
def mac_operation(pattern, filter_matrix):
    """같은 위치끼리 곱하고(Multiply) 모두 누적해서 더한다(Accumulate)."""
    size = pattern.size
    score = 0.0
    for row in range(size):
        for col in range(size):
            score += pattern.get(row, col) * filter_matrix.get(row, col)
    return score


def measure_mac_time(pattern, filter_matrix, repeat=REPEAT_COUNT):
    """MAC 연산 함수 호출 구간만 측정해 평균 시간(ms)을 돌려준다."""
    total_ms = 0.0
    for _ in range(repeat):
        started = time.perf_counter()
        mac_operation(pattern, filter_matrix)
        ended = time.perf_counter()
        total_ms += (ended - started) * 1000.0
    return total_ms / repeat


def compare_scores(score_a, score_b):
    """허용오차(epsilon) 기반 비교. 1이면 A 우세, -1이면 B 우세, 0이면 동점."""
    if abs(score_a - score_b) < EPSILON:
        return 0
    if score_a > score_b:
        return 1
    return -1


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
    guide = '입력 형식 오류: 각 줄에 %d개의 숫자를 공백으로 구분해 입력하세요.' % size

    while True:
        print('%s (%d줄 입력, 공백 구분)' % (title, size))
        rows = []
        valid = True

        for _ in range(size):
            line = input()
            tokens = line.split()

            if len(tokens) != size:
                print(guide)
                print('  -> 입력한 값의 개수: %d개' % len(tokens))
                valid = False
                break

            try:
                rows.append([float(token) for token in tokens])
            except ValueError:
                print(guide)
                print('  -> 숫자로 바꿀 수 없는 값이 있습니다: %s' % line.strip())
                valid = False
                break

        if not valid:
            print('다시 입력해 주세요.\n')
            continue

        try:
            return Matrix.from_rows(rows)
        except ValueError as error:
            print('입력 오류: %s' % error)
            print('다시 입력해 주세요.\n')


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
    time_a = measure_mac_time(pattern, filter_a)
    time_b = measure_mac_time(pattern, filter_b)
    average_time = (time_a + time_b) / 2.0

    result = compare_scores(score_a, score_b)
    if result > 0:
        verdict = 'A'
    elif result < 0:
        verdict = 'B'
    else:
        verdict = '판정 불가 (|A-B| < %g)' % EPSILON

    print()
    print('#----------------------------------------')
    print('# [3] MAC 결과')
    print('#----------------------------------------')
    print('A 점수: %s' % format_number(score_a))
    print('B 점수: %s' % format_number(score_b))
    print('연산 시간(평균/%d회): %.3f ms' % (REPEAT_COUNT, average_time))
    print('판정: %s' % verdict)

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
            label = normalize_label(label_key)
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
    """한 케이스를 판정한다. 결과 사전을 돌려주며 절대 예외로 종료하지 않는다."""
    result = {
        'key': case_key,
        'cross_score': None,
        'x_score': None,
        'verdict': None,
        'expected': None,
        'passed': False,
        'reason': '',
    }

    size = extract_size_from_key(case_key)
    if size is None:
        result['reason'] = '키에서 크기(N)를 추출할 수 없음'
        return result

    if not isinstance(case_value, dict):
        result['reason'] = '패턴 항목이 사전(dict) 형식이 아님'
        return result

    expected = normalize_label(case_value.get('expected'))
    result['expected'] = expected
    if expected is None:
        result['reason'] = '알 수 없는 expected 값: %r' % case_value.get('expected')
        return result

    try:
        pattern = Matrix.from_rows(case_value.get('input'))
    except (ValueError, TypeError) as error:
        result['reason'] = '패턴 배열 오류: %s' % error
        return result

    if size not in filter_table:
        result['reason'] = 'size_%d 필터가 없음' % size
        return result

    if pattern.size != size:
        result['reason'] = ('크기 불일치: 키는 size_%d 인데 input은 %dx%d'
                            % (size, pattern.size, pattern.size))
        return result

    filters = filter_table[size]
    if filters[LABEL_CROSS].size != pattern.size:
        result['reason'] = ('크기 불일치: 필터 %dx%d vs 패턴 %dx%d'
                            % (filters[LABEL_CROSS].size, filters[LABEL_CROSS].size,
                               pattern.size, pattern.size))
        return result

    cross_score = mac_operation(pattern, filters[LABEL_CROSS])
    x_score = mac_operation(pattern, filters[LABEL_X])
    result['cross_score'] = cross_score
    result['x_score'] = x_score

    compared = compare_scores(cross_score, x_score)
    if compared > 0:
        verdict = LABEL_CROSS
    elif compared < 0:
        verdict = LABEL_X
    else:
        verdict = LABEL_UNDECIDED

    result['verdict'] = verdict
    result['passed'] = (verdict == expected)
    if not result['passed']:
        if verdict == LABEL_UNDECIDED:
            result['reason'] = '동점(UNDECIDED) 처리 규칙에 따라 FAIL'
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
                print('판정: FAIL | 사유: %s' % result['reason'])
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
    print('총 테스트: %d개' % total)
    print('통과: %d개' % passed)
    print('실패: %d개' % failed)

    if failed > 0:
        print()
        print('실패 케이스:')
        for item in results:
            if not item['passed']:
                print('- %s: %s' % (item['key'], item['reason']))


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
    """크기(NxN) / 평균 시간(ms) / 연산 횟수(N^2) 표를 출력한다."""
    print('%-8s %-14s %s' % ('크기', '평균 시간(ms)', '연산 횟수'))
    print('-' * 40)
    for size in sizes:
        if size not in inputs:
            continue
        pattern, filter_matrix = inputs[size]
        average_ms = measure_mac_time(pattern, filter_matrix)
        print('%-8s %-14.3f %d' % ('%dx%d' % (size, size), average_ms, size * size))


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
        print('1 또는 2 중에서 선택하세요.')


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
