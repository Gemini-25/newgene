"""실시간 관찰 화면(뷰어).

구성
    protocol  : 화면 ↔ 워커 메시지 형식과 변환 도우미 (Qt 없음)
    worker    : 백그라운드 프로세스에서 Runner 를 돌리는 SimWorker (Qt·torch 없음)
    client    : 워커 프로세스(또는 같은 프로세스 모드)를 다루는 SimClient (Qt 없음)
    model     : 화면 쪽 상태 사본(지표·사건·설정·분기) (Qt 없음)
    style     : 한글 글꼴, 어두운 테마, 색
    world     : 세계 화면(ImageItem), 도구 입력, 따라가기 카메라, 알림(토스트)
    timeline  : 타임라인(되감기 슬라이더 + 사건 표시)
    panels    : PanelSpec(line/heatmap/table/gallery/image/bars) 그리기
    inspector : 개체 들여다보기 창
    controls  : 조정값 슬라이더, 도구 팔레트, 사건 기록, 분기 목록
    app       : 메인 창과 진입점 ``main(exp_id, preset, seed)``

이 패키지를 import 해도 Qt 는 불러오지 않는다(워커 프로세스가 가볍게 뜨도록).
"""
