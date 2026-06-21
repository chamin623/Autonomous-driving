# ===== 라이브러리 불러오기 =====

import veluna             # Veluna(aitinoai)의 메인 라이브러리, 로봇 제어 API
import torch              # PyTorch: 딥러닝 모델 처리용(이미지 -> 신경망 -> 예측)
import cv2                # OpenCV: 이미지 처리용(영상처리 + 시각화)
import numpy as np        # 수학 연산용
import time               # 시간 제어용
import logging            # 로그 메시지 관리용(INFO, WARNING, ERROR)
from ultralytics import YOLO    # YOLO: 객체 인식 및 차선 분할 모델 로드용(객체 감지 + 분할)

# ===== 설정값 정의 =====
CENTER_ANGLE = 270.0                # LiDAR 기준으로 270도 방향을 주차 중심축
MAX_DIST = 700                      # 대칭 분석에 사용할 최대 거리 (mm)
CENTER_CHECK_TOLERANCE = 5.0        # 중심 차단 검사를 위한 각도 허용치(+/- 5도)
SYMMETRY_TOLERANCE_MM = 70.0        # 대칭 오차 허용치 (mm)
MIN_ANGLE, MAX_ANGLE = 180.0, 360.0 # LiDAR 전체 360도 중에서 뒤쪽 절반 영역만 범위 지정

CONF = 0.4        # 최소 신뢰도
ROW_STEP = 10     # 중심선 샘플링 간격
THICK = 2         # 중심선 두께
ALPHA = 0.4       # 마스크 투명도

seg_model = YOLO("lane5.pt")    # 객체 인식 모델 이름
obj_model = YOLO("object4.pt")  # 차선 분할 모델 이름
colors = None   # 객체 감지용 색상 캐시

# ===== 함수 정의 =====

# 라이다 데이터 처리 함수
# 앞이나 뒤쪽에 가장 가까운 장애물들이 평균적으로 얼마나 가까운가?
# 전방(0~20도, 340~360도) 및 후방(160~200도) 범위에서 가장 가까운 거리 10개 평균을 반환

def get_small_10(angles, distances): 
    mask_front_1 = (angles >= 0) & (angles <= 20) # 0~20도 구간 선택
    mask_front_2 = (angles >= 340) & (angles <= 360) # 340~360도 구간 선택
    mask_rear = (angles >= 160) & (angles <= 200) # 후방 근처(차량 뒤쪽 방향 주변 40도 범위를 선택)
    combined_mask = mask_front_1 | mask_front_2 | mask_rear # 전방, 후방의 근거리 구조만 추출

    relevant_distances = distances[combined_mask] # 마스크가 True인 위치의 거리들만 꺼내옴(해당방향 거리만 추출)
    if relevant_distances.size > 0: # 거리 데이터가 하나라도 있어야 계산 가능
        smallest_10_distances = np.sort(relevant_distances)[:10] 
        # np.sort() 거리배열을 오름 차순으로 정렬, [:10] 가장 작은값 10개 선택
        # 가장 가까운 물체 쪽의 거리들만 추출
        return np.mean(smallest_10_distances) # 가까운 값 몇개의 평균을 사용(근접 장애물 대표 거리를 만들기 위함)
    else: # 거리데이터가 없다면
        return 0.0 


# ---------------------------------------------------------------------------------
# 270도 축 기준 좌우 대칭성 분석
# 로봇의 후방(180도~360도) 영역을 담당하는 LiDAR 센서 데이터의 좌우 대칭 오차를 연산
# 로봇이 T자 주차 공간 중앙에 비뚤어지지 않고 정렬되었는지 판단하는 기준
# 오차 평균이 설정치(70mm) 이하일 때 완벽한 정렬로 판단

def check_270_symmetry_status(angles:np.ndarray, distances:np.ndarray)-> tuple: 
    # 중심이 막혀있는지 먼저 확인
    center_mask = (angles >= CENTER_ANGLE - CENTER_CHECK_TOLERANCE) & (angles <= CENTER_ANGLE + CENTER_CHECK_TOLERANCE)
    # 범위 : 265도 ~ 275도(270도 축 바로 주변의 데이터만 확인)
    if np.any(distances[center_mask] < MAX_DIST):
        return False, f"중심 차단 (물체감지 : {MAX_DIST}mm 이내)"
    valid_mask = (angles >=MIN_ANGLE) & (angles <= MAX_ANGLE) & (distances < MAX_DIST)
    valid_angles, valid_dists = angles[valid_mask], distances[valid_mask]
    # 분석할 데이터 범위를 제한(180도~360도 구간만 사용, 700mm보다 가까운 거리만 사용)
    # 데이터 부족한지 검사
    if valid_angles.size < 2:
        return False, "데이터 부족"

    # 중심 기준 한쪽만 고르기
    source_mask = valid_angles > CENTER_ANGLE
    source_angles, source_dists = valid_angles[source_mask], valid_dists[source_mask]
    # 270도 보다 큰 각도만 => 기준축 한쪽편만 source로 삼음
    if source_angles.size == 0:
        return False, "대칭 쌍 없음"
    # 270도보다 큰 각도 구간에 유효 데이터가 하나도 없으면 대칭 비교할 쌍이 없음 => 실패

    # 대칭 각도 계산
    target_angles = 2 * CENTER_ANGLE - source_angles
    # 기준축이 270도 일 때 어떤 각도의 대칭점 계산
    # 공식 : 대칭각 = 2 x 중심각 - 원래각

    # 실제 가장 가까운 각도 찾기
    # 코드 존재 이유 : 라이다는 모든 각도가 정확히 측정되는 것이 아니므로, target angle과 정확히 일치하는 각도가 없을 수 있음
    diff_matrix = np.abs(valid_angles - target_angles[:, np.newaxis]) #각 target angle마다 valid_angles 전체와 차이를 계산한 행렬
    closest_indices = np.argmin(diff_matrix, axis=1) # 각 target angle에 대해 가장 가까운 실제 각도 위치를 찾음
    
    # 거리 오차계산
    # error: 각 대칭 쌍의 거리 차이 목록
    errors = np.abs(source_dists - valid_dists[closest_indices])

    # 평균 오차 계산
    # 전체 대칭 오차를 하나의 숫자로 요약
    # 값이 작을수록 좌우 구조 대칭, 클수록 좌우 구조 비대칭
    mean_error = np.mean(errors)
    
    # 최종 대칭 판단
    # 270도 축을 기준으로 좌우 거리구조를 비교해서 평균 오차가 작으면 대칭, 크면 비대칭으로 판단
    # 주차 상황에서 로봇이 중앙에 잘 위치했는지 판단하는 기준으로 사용
    if mean_error <= SYMMETRY_TOLERANCE_MM:
        return True, f"대칭 (평균오차 : {mean_error:.2f}mm)"
    else:
        return False, f"비대칭 (평균오차 : {mean_error:.2f}mm)"


# ---------------------------------------------------------------------------------
# 신호등 색상 분석
# 신호등 영역 내에서 가장 밝은 위치를 찾아 현재 신호 상태를 판별
# 이미지를 세로로 3등분하여 상단(빨강/정지), 중단(노랑/서행), 하단(초록/주행) 중 가장 밝은 구역의 모드를 반환

def get_traffic_mode(cropped):
    hsv = cv2.cvtColor(cropped, cv2.COLOR_BGR2HSV) # BGR 이미지를 HSV 색상 공간으로 변환
    v_channel = hsv[:, :, 2] # 명도(Value) 채널만 추출(빛의 밝기 성분만 활용하기 위함)
    height, width = v_channel.shape # 잘라낸 신호등 이미지의 세로 및 가로 크기 획득
    section_height = height // 3 # 신호등 순서를 구분하기 위해 세로 높이를 3등분
    
    brightness_values = [
        int(np.mean(v_channel[i * section_height:(i + 1) * section_height if i < 2 else height, :]))
        for i in range(3)
    ]
    # 각 구역(상/중/하)의 명도 평균값을 계산하여 배열로 저장
    # i=0: 상단 구역 평균, i=1: 중단 구역 평균, i=2: 하단 구역 평균 연산
    
    brightest_index = brightness_values.index(max(brightness_values))
    # 세 구역 중 가장 밝은(명도 평균값이 가장 큰) 구역의 인덱스(0, 1, 2)를 탐색
    
    #return ["stop", "slow", "go"][brightest_index] 
    # 인덱스 결과에 따라 모드 매칭 (0: 정지, 1: 서행, 2: 주행)
    
    # 0: 상단(Red/Stop), 1: 중단(Yellow/Slow), 2: 하단(Green/Go)
    return ["stop", "slow", "go"][brightest_index]

    # 현장 실습 당시 신호등인식 센서 환경에 따라 
    # 항상 통과하도록 'return "go"'로 임시 고정하여 테스트를 진행함.


# ---------------------------------------------------------------------------------
# 카메라 + LiDAR 정보를 합쳐서 움직임 결정
""" 객체 감지 결과와 주행 모드 반환
    입력 frame : 카메라 이미지 1장, angles : LiDAR 각도 데이터, distances : LiDAR 거리 데이터
    출력 out : 객체 박스와 라벨이 그려진 이미지, mode : 현재 주행 모드 문자열, small10 : 전/후방 가까운 거리 10개의 평균값, 
    is_symmetrical : 270도 기준 좌우 대칭 여부
"""

def detect_objects(frame, angles, distances):
    global colors # 클래스별 박스 색상을 저장하는 전역변수
    mode = "go" # 기본 주행모드는 "go"

    # 1. LiDAR 입력을 numpy 배열 변환
    angles = np.array(angles)
    distances = np.array(distances)

    # 2. 카메라 이미지로 객체 인식 수행
    # frame을 object_model에 넣어 YOLO 같은 탐지 모델 결과를 받아옴
    # 결과에는 박스 위치, 클래스 id, 신뢰도 등이 들어있음
    obj_results = veluna.ai.get_model_output(frame, object_model)

    # 3. 클래스 별 색상 초기화(최초1회)
    # colors가 아직 없고(obj_results가 존재할 때만) 클래스 id마다 
    # 랜덤 색상을 한번만 생성(같은 클래스는 같은 색으로 표시 가능)
    if colors is None and obj_results:
        colors = {i : tuple(np.random.randint(0, 256, 3).tolist()) for i in obj_results[0].names.keys()}
        #{0 : (123, 45, 200), 1:(10,220, 90), 2:(255,0,30)}

    # 4. LiDAR 판단
    # 앞서 정의한 2개의 함수(get_small_10, check_270_symmetry_status)를 사용하여
    # 공간이 충분한지 + 현재 위치가 중앙에 가까운지를 동시에 판단
    is_symmetrical, _ = check_270_symmetry_status(angles, distances)
    small10 = get_small_10(angles, distances)

    # 5. 출력용 이미지 복사
    # 원본 frame에 바로 그리지 않고 복사본에 박스/텍스트를 그림
    out = frame.copy()

    # 6. 객체 인식 결과 하나씩 순회
    # obj_results 안에는 이미지 1장에 대한 탐지 결과가 들어있음
    # result.boxes에는 감지된 박스들이 들어있음
    for result in obj_results:
        for box in result.boxes:
            # 박스 좌표 추출
            # xyxy 형식 => (왼쪽 위 x, 왼쪽 위 y, 오른쪽 아래 x, 오른쪽 아래 y)
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            # conf : 탐지 신뢰도, cls_id : 객체 클래스 번호
            conf, cls_id = box.conf[0], int(box.cls[0])

            # 신뢰도가 CONF보다 낮으면 무시
            if conf < CONF:
                continue
            # 클래스 이름 추출
            cname = result.names[cls_id]
            # 해당 클래스에 대응되는 색상 가져오기
            color = colors[cls_id]
            # 화면에 표시할 라벨 문자열
            label = f"{cname} {conf:.2f}"

            # 7. 화면에 객체 박스와 라벨 그리기
            # 사각형 박스 표시
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
            # 라벨 텍스트 표시
            cv2.putText(out, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            # (x1, y1 - 10) : 박스 위쪽에 텍스트 표시
            # cv2.FONT_HERSHEY_SIMPLEX : 글꼴
            # 0.5 : 글자 크기
            # color : 글자색
            # 2 : 글자두께

            # 8. 객체 종류에 따라 모드 결정
            # 빨간 신호등이면 정지
            if cname == "traffic-r":
                mode = "stop"
            # 주차 표지판이 보이고, 박스의 아래쪽(y2)이 충분이 낮게 잡혔으면
            # 화면에서 어느정도 가까이 온 주자표지판
            elif cname =="park-sign" and y2 > 250:
                # 라이다 기준으로 좌우 대칭이고 주변이 너무 가깝지 않다면 주차 가능 상태로 판단
                if is_symmetrical and small10 > 450:
                    mode = "park"
                # 주변이 너무 가까우면 멈춤
                elif small10 < 400:
                    mode = "stop"
            # 주차 금지 표지판이면 주변공간이 충분하다면 go, 너무 가까우면 escape 모드
            elif cname == "nopark-sign":
                mode = "go" if small10 > 400 else "escape"

            # 장애물 표지판이면 왼쪽 회피
            elif cname == "obs-sign":
                mode = "left"

            # 좌회전 표지판이고, 박스높이가 어느정도 크면(충분히 가까이 인식되면) 왼쪽 회피
            elif cname == "left-sign" and abs(y2 - y1) > 22:
                mode = "left"
                #박스 높이 출력(디버깅)
                print(abs(y2 - y1))
            # 서행 표지판이면 slow    
            elif cname =="slow-sign":
                mode = "slow"
                # 표지판이 더 크게 잡히면 slow-left로 변경
                if abs(y2 - y1) > 24:
                    mode = "slow-left"          

    # 9. 최종 결과 반환        
    return out, mode, small10, is_symmetrical


# ---------------------------------------------------------------------------------
# 차선 인식 및 조향값 계산

def detect_lane(frame):
    seg_results = veluna.ai.get_model_output(frame, segmentation_model)
    r = seg_results[0]
    out = frame.copy()
    steer = 0

    if r.masks is None or len(r.masks) == 0:
        return out, steer

    H, W = frame.shape[:2]
    overlay = out.copy()
    clss, confs = r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy()

    # 마스크 표시
    for poly, c, cf in zip(r.masks.xy, clss, confs):
        if cf < CONF:
            continue
        cv2.fillPoly(overlay, [poly.astype(np.int32)], (255, 0, 0))
    out = cv2.addWeighted(overlay, ALPHA, out, 1 - ALPHA, 0)

    # 중심선 계산
    best_idx = int(np.argmax(confs))
    mask_lowres = r.masks.data[best_idx].cpu().numpy()
    mask_resized = cv2.resize(mask_lowres, (W, H), interpolation=cv2.INTER_NEAREST)
    bin_mask = (mask_resized > 0.5).astype(np.uint8)

    center_points = [(int(xs.mean()), y)
                     for y in range(0, H, ROW_STEP)
                     if (xs := np.where(bin_mask[y] == 1)[0]).size > 0]

    for j in range(1, len(center_points)):
        cv2.line(out, center_points[j - 1], center_points[j], (0, 0, 255), THICK)

    if center_points:
        avg_cx = int(np.mean([x for x, _ in center_points]))
        cv2.line(out, (avg_cx, 0), (avg_cx, H), (0, 255, 255), 2)
        err = avg_cx - W // 2
        steer = max(min(int(err / 10), 10), -10)
        cv2.putText(out, f"err: {err}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
         (0, 255, 255), 2)
        cv2.putText(out, f"STEER: {steer:+.2f}", (10, 60), 
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    return out, steer


# ---------------------------------------------------------------------------------
# 차량 제어
# mode에 따라 모터 제어

def control_robot(mode, steer):
    if mode == "go":
        veluna.control.set_motor(int(steer), int(steer), 3)

    elif mode == "slow":
        veluna.control.set_motor(int(steer), int(steer), 1)
    elif mode == "slow-left":
        veluna.control.set_motor(-10, -10, 1)

    elif mode == "park":
        veluna.control.set_motor(0, 0, 2)
        time.sleep(2)
        veluna.control.set_motor(10, 10, 2)
        time.sleep(3)
        veluna.control.set_motor(0, 0, -2)
        time.sleep(3)
        veluna.control.set_motor(7, 7, -2)
        time.sleep(3.2)
        veluna.control.set_motor(0, 0, 0)
        time.sleep(5)

    elif mode == "escape":
        time.sleep(1)
        veluna.control.set_motor(10, 10, 2)
        time.sleep(1)
        veluna.control.set_motor(-10, -10, -2)
        time.sleep(1)
        veluna.control.set_motor(8, 8, 2)
        time.sleep(1)
        veluna.control.set_motor(0, 0, 2)
        time.sleep(2)

    elif mode == "stop":
        veluna.control.set_motor(0, 0, 0)

    elif mode == "left":
        veluna.control.set_motor(-10, -10, 3)


# ---------------------------------------------------------------------------------
# 객체 감지 + 차선 인식 + LiDAR 대칭 분석
# 카메라의 시각 정보(YOLO)와 LiDAR의 거리 정보를 결합하여 
# 로봇의 주행 모드(Stop, Slow 등)와 속도/조향 제어값을 최종 결정

def process_frame(frame, angles, distances):
    obj_out, mode, small5, is_symmetrical = detect_objects(frame, angles, distances)
    lane_out, steer = detect_lane(obj_out)

    # 정보 표시
    cv2.putText(lane_out, f"mode: {mode}", (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.putText(lane_out, f"lidar: {small5:.1f}", (10, 120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.putText(lane_out, f"symm: {is_symmetrical}", (10, 150),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    return lane_out, mode, steer