#!/bin/sh
# 상태(라벨)별로 CSV 를 나눈다.  사용법: sh split_by_state.sh <이름> <30초 파일들 글롭> <10초 파일들 글롭> <출력 폴더>
# 30초 파일은 8번째 컬럼(label), 10초 파일은 7번째 컬럼(라벨코드)을 기준으로 나눈다. 헤더는 각 파일에 그대로 붙는다.
NAMES="normal sway slow_flow occlusion fast_flow low_volume line_pull sensor_error complete"
mkdir -p "$4/full_30s" "$4/basic_10s"
awk -F, -v out="$4/full_30s" -v names="$NAMES" 'BEGIN{k=split(names,n," "); for(i=1;i<=k;i++) code[n[i]]=i-1}
  FNR==1{ if(NR==1) for(i=1;i<=k;i++) print > (out "/" (i-1) "_" n[i] ".csv"); next }
  { print > (out "/" code[$8] "_" $8 ".csv") }' $2 &
awk -F, -v out="$4/basic_10s" -v names="$NAMES" 'BEGIN{k=split(names,n," ")}
  FNR==1{ if(NR==1) for(i=1;i<=k;i++) print > (out "/" (i-1) "_" n[i] ".csv"); next }
  { print > (out "/" $7 "_" n[$7+1] ".csv") }' $3 &
wait
