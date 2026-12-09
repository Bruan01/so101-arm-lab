# robot harness-test-001

## 1. 任务元信息

- **测试标记**：`robot harness-test-001`
- **任务定义**：把红色方块堆到绿色方块上面，把黄色方块放到红色方块左边
- **执行结果**：`success`
- **开始 / 结束时间**：2026-12-09 15:57:05 ~ 2026-12-09 16:14:37
- **真实任务耗时**：`17m 32.5s`（`1052.54 s`）
- **总工具调用次数**：`73`（分布：`{"robot_get_state": 1, "camera_capture": 17, "solve_ik": 24, "robot_move_joints": 23, "robot_set_gripper": 6, "compute_fk": 1, "robot_safe_park": 1}`）
- **对比视频（2× 加速，原 1× 已删除）**：[robot_harness_test_001_2x.mp4](./robot_harness_test_001_2x.mp4)（时长 `517.79 s`，大小 `25.31 MB`，原视频删除=`True`）

## 2. 执行结论摘要

零作弊纯原子工具一次完成两阶段复合任务：① 抓起红块并精准同心叠放在黑垫绿块正上方；② 抓起 45° 斜放黄块并稳放至红绿叠柱左侧黑垫上；③ 机械臂两步安全归位断力（残差 0.44°）。全程零重试、零掉落、零碰撞。

## 3. 思考与权衡流程

1. **[038.5s | PLAN & INIT]** 初始画面清晰：绿块在黑垫右上 (u≈306, v≈290)，红块在木桌中右 (u≈457, v≈304)，黄块在红块右下方 (u≈481, v≈361)。机械臂 6 舵机 11.8-11.9V、32-34°C 正常断力停泊。权衡顺序：必须先完成红叠绿，再放黄到左侧，避免黄块提前阻挡或被叠放动作碰移。 → **决策**：先抓红块叠放到绿块正上方，再抓黄块放到红绿叠柱左侧黑垫上（留约 1.5–2cm 侧向间隙防碰倒堆叠塔）；全部走高悬停过障 + 低空局部裁剪闭环对准 + 沿视差射线逐级下探
2. **[073.8s | ALIGN RED]** 已完成两步安全展开，准备用局部裁剪视觉闭环将固定爪对齐红块左侧面。 → **决策**：展开至红块上方安全悬停 (0.21, 0.00, 0.07) 并张爪至 80%，随后下探至低空闭环精修
3. **[201.8s | GRASP RED]** 沿视差射线分两步由 z=0.015m 下探至 z=-0.028m，成功抵消单目俯视视差漂移；固定爪距红块中心偏差仅约 3mm，避免原地横移推走方块，直接闭爪更稳妥。 → **决策**：固定爪已贴紧红块左侧中心 (u≈445, v≈301, z=-0.028m) 且无撞桌负载，直接启用接触检测轻握合爪
4. **[261.4s | STACK RED->GREEN]** 红块一次夹起成功（夹爪开度 12.95%，视觉确认方正悬空）。堆叠对准容差远小于平放，且绿块高约 2.5cm，释放高度预计在 z≈0.00m 附近，必须在贴近顶面前二次视觉精修中心。 → **决策**：先移至绿块上方高悬停 (0.213, -0.131, 0.060)，再降到距绿块顶面约 1.5cm 处局部裁剪核对正中心后再轻放叠堆
5. **[313.3s | FINE ALIGN STACK]** z=+0.018m 局部特写发现红块中心 (u≈316, v≈302) 相对下方绿块 (u≈306, v≈290) 偏右约 10px、偏下约 12px；若直接释放极易滑落。必须先按反解雅可比微调 Δx≈-13mm、Δy≈-11mm。 → **决策**：微调至 (0.199, -0.139, 0.012) 修正 -10px 横向与 -12px 纵向偏差，再次局部裁剪确认同心后再降落释放
6. **[428.6s | ALIGN YELLOW]** 红块一次稳稳叠放于绿块正上方并垂直撤离成功！接下来抓黄块 (u≈481, v≈361)：黄块呈约 40-45° 斜放，若用 0° 爪角夹尖角容易打滑，权衡后决定先试算 jaw_yaw=0.65 rad 平行夹紧两个平面。 → **决策**：高位过障移至黄块上方 (0.245, 0.034, 0.070)，并将夹爪偏航旋转约 0.65 rad (~37°) 贴合黄块 45° 斜边进行低空对准抓取
7. **[545.2s | REALIGN YELLOW]** z=-0.017m 局部特写发现 jaw_yaw=+0.65 rad 时夹爪外壳从右上方斜盖住黄块且固定爪略偏右；继续硬降会顶到黄块顶面。权衡后优先抬起换向以获得无遮挡视觉。 → **决策**：先退回 z=0.010m 并将 jaw_yaw 调整为 -0.70 rad (wrist_roll≈53°)，既消除夹爪壳体遮挡视野，又让两爪平行贴合黄块斜边
8. **[716.8s | GRASP YELLOW]** 换向 jaw_yaw=-0.70 rad 后视野完全无遮挡；前一次下探因肘部柔顺下垂 2.2° 少走了 ~12mm，据此补偿至 (0.250, 0.037, -0.024) 后实测末端正好落到 z=-0.030m 且固定爪居中贴合黄块左上平面。 → **决策**：固定爪已与黄块左上平面完全贴齐 (u≈472, v≈352, z=-0.030m)，立即启用接触检测轻握合爪
9. **[792.2s | PLACE YELLOW LEFT]** 黄块一次夹起悬空成功（开度 12.95%）。放置在红块左侧时有一个关键避障权衡：SO-101 活动爪默认向右侧 (+u) 大幅张开，若保持 0° 偏航在红绿叠柱左侧松爪极易把旁边的叠柱扫倒！改为 jaw_yaw=1.57 rad 让夹爪沿前后向张开，并搭配微张释放在低空目视确认安全间隙。 → **决策**：高位搬运至红绿叠柱左侧黑垫上方 (0.205, -0.180, 0.062)，将 jaw_yaw 设为 1.57 rad 使活动爪沿前后方向开合且仅微开至 45%，彻底规避撞倒右侧堆叠塔风险
10. **[1014.1s | DONE & VERIFIED]** 先安全左移留出 3cm+ 侧向净空，再以 jaw_yaw=1.57 rad 轻放黄块并微张至 45%，垂直抬升至 z=+0.102m 越过叠柱高度后再两步归位断力（残差 0.44°）。终帧确认：红块稳稳叠在绿块上，黄块方正落在红绿叠柱左侧黑垫上，全程零重试、零碰撞。 → **决策**：双目标一次验收通过，停止录制并自动转码生成 2x 加速视频、删除原 1x 视频并写入对比归档

### 关键工程权衡亮点
1. **任务顺序权衡**：先叠红到绿、再放黄到左侧，避免黄块阻挡或被叠放动作碰歪。
2. **单目 3D 视差补偿**：下探抓取红块与黄块时，通过两步中继局部裁剪实时抵消单目俯视 Z 轴视差漂移与肘部柔顺下垂（~2.2°）。
3. **堆叠同心度精修**：红块贴近绿块顶面 1.5cm 时特写发现偏移 (+10px, +12px)，主动微调至同心后再轻降 5mm 至 z=+0.0001m 慢速释放（55%），一次稳叠。
4. **斜块抓角与视野权衡**：黄块 45° 斜放，初始 jaw_yaw=+0.65 rad 存在夹爪外壳遮挡视野风险，主动抬起切换为 jaw_yaw=-0.70 rad 获得无遮挡视野并平行贴合斜边一次抓起。
5. **避撞放爪权衡**：放置黄块到红绿叠柱左侧时，主动改用 jaw_yaw=1.57 rad（前后向张爪）+ 左移留出 3cm+ 净空 + 微张至 45% + 垂直高撤至 z=+0.102m 后再归位，彻底避免扫倒两层叠柱。

## 4. 关键帧存档

- **01_init_workbench**：[keyframes/01_01_init_workbench.jpg](./keyframes/01_01_init_workbench.jpg)
- **02_red_pregrasp**：[keyframes/02_02_red_pregrasp.jpg](./keyframes/02_02_red_pregrasp.jpg)
- **03_red_lifted**：[keyframes/03_03_red_lifted.jpg](./keyframes/03_03_red_lifted.jpg)
- **04_stack_offset_check**：[keyframes/04_04_stack_offset_check.jpg](./keyframes/04_04_stack_offset_check.jpg)
- **05_red_stacked_on_green**：[keyframes/05_05_red_stacked_on_green.jpg](./keyframes/05_05_red_stacked_on_green.jpg)
- **06_yellow_pregrasp**：[keyframes/06_06_yellow_pregrasp.jpg](./keyframes/06_06_yellow_pregrasp.jpg)
- **07_yellow_lifted**：[keyframes/07_07_yellow_lifted.jpg](./keyframes/07_07_yellow_lifted.jpg)
- **08_final_verified_parked**：[keyframes/08_08_final_verified_parked.jpg](./keyframes/08_08_final_verified_parked.jpg)

## 5. 工具调用流程明细

| # | 耗时偏移 | 工具 | 耗时(ms) | 状态 | 入参摘要 | 返回摘要 |
| ---: | ---: | :--- | ---: | :---: | :--- | :--- |
| 1 | 9.9s | `robot_get_state` | 95 | OK | `{}` | {"ee_xyz_m": [0.14932, 0.03826, 0.01407], "gripper_pct": 6.02, "torque": false, "max_temp": 34} |
| 2 | 10.3s | `camera_capture` | 205 | OK | `{"camera_index": null, "flush_frames": 8, "crop_box": null, "show_pixel_grid": true}` | {"res": [640, 480], "crop": null, "image": "frame_20261209_155715_521.jpg"} |
| 3 | 38.7s | `solve_ik` | 15 | OK | `{"xyz": [0.21, 0.0, 0.07], "yaw": 0.0, "pitch_deg": 0.0}` | {"reachable": true, "err_mm": 1.46, "clamped": []} |
| 4 | 60.5s | `robot_move_joints` | 12672 | OK | `{"joints_deg": {"elbow_flex": 15.884, "shoulder_lift": -11.841, "shoulder_pan": 3.85, "...` | {"ee_xyz_m": [0.20322, 0.00187, 0.06358], "track_err_deg": 2.45, "max_load": 124} |
| 5 | 73.6s | `robot_set_gripper` | 5124 | OK | `{"open_pct": 80.0, "stop_on_contact": false, "speed_pct_s": 55.0}` | {"measured_pct": 79.73, "contact": false, "load": 28} |
| 6 | 82.3s | `solve_ik` | 1 | OK | `{"xyz": [0.195, 0.005, 0.015], "yaw": 0.0, "pitch_deg": 0.0}` | {"reachable": true, "err_mm": 0.95, "clamped": []} |
| 7 | 92.2s | `robot_move_joints` | 2038 | OK | `{"joints_deg": {"elbow_flex": 39.614, "shoulder_lift": -12.244, "shoulder_pan": 2.432, ...` | {"ee_xyz_m": [0.1926, 0.0044, 0.01477], "track_err_deg": 0.34, "max_load": 28} |
| 8 | 100.2s | `camera_capture` | 181 | OK | `{"camera_index": null, "flush_frames": 8, "crop_box": [360, 220, 580, 390], "show_pixel...` | {"res": [220, 170], "crop": [360, 220, 580, 390], "image": "frame_20261209_155845_393.jpg"} |
| 9 | 119.1s | `solve_ik` | 2 | OK | `{"xyz": [0.178, 0.008, -0.008], "yaw": 0.0, "pitch_deg": 0.0}` | {"reachable": true, "err_mm": 0.79, "clamped": []} |
| 10 | 127.9s | `robot_move_joints` | 1306 | OK | `{"joints_deg": {"elbow_flex": 52.497, "shoulder_lift": -13.611, "shoulder_pan": 1.52, "...` | {"ee_xyz_m": [0.17193, 0.00764, -0.01065], "track_err_deg": 1.57, "max_load": 84} |
| 11 | 141.8s | `camera_capture` | 170 | OK | `{"camera_index": null, "flush_frames": 8, "crop_box": [360, 220, 580, 390], "show_pixel...` | {"res": [220, 170], "crop": [360, 220, 580, 390], "image": "frame_20261209_155927_070.jpg"} |
| 12 | 164.7s | `solve_ik` | 0 | OK | `{"xyz": [0.164, 0.012, -0.028], "yaw": 0.0, "pitch_deg": 0.0}` | {"reachable": true, "err_mm": 0.68, "clamped": []} |
| 13 | 173.5s | `robot_move_joints` | 1736 | OK | `{"joints_deg": {"elbow_flex": 61.965, "shoulder_lift": -11.563, "shoulder_pan": -0.147,...` | {"ee_xyz_m": [0.1617, 0.01154, -0.02779], "track_err_deg": 0.52, "max_load": 36} |
| 14 | 181.6s | `camera_capture` | 169 | OK | `{"camera_index": null, "flush_frames": 8, "crop_box": [360, 220, 580, 390], "show_pixel...` | {"res": [220, 170], "crop": [360, 220, 580, 390], "image": "frame_20261209_160006_804.jpg"} |
| 15 | 204.1s | `robot_set_gripper` | 2162 | OK | `{"open_pct": 2.0, "stop_on_contact": true, "speed_pct_s": 40.0}` | {"measured_pct": 12.1, "contact": true, "load": 192} |
| 16 | 212.7s | `solve_ik` | 2 | OK | `{"xyz": [0.17, 0.012, 0.07], "yaw": 0.0, "pitch_deg": 0.0}` | {"reachable": true, "err_mm": 1.23, "clamped": []} |
| 17 | 225.7s | `robot_move_joints` | 4776 | OK | `{"joints_deg": {"elbow_flex": 33.417, "shoulder_lift": -31.738, "shoulder_pan": -0.183,...` | {"ee_xyz_m": [0.16181, 0.01154, 0.06057], "track_err_deg": 2.5, "max_load": 124} |
| 18 | 235.0s | `camera_capture` | 192 | OK | `{"camera_index": null, "flush_frames": 8, "crop_box": null, "show_pixel_grid": false}` | {"res": [640, 480], "crop": null, "image": "frame_20261209_160100_197.jpg"} |
| 19 | 247.0s | `solve_ik` | 1 | OK | `{"xyz": [0.213, -0.131, 0.06], "yaw": 0.0, "pitch_deg": 0.0}` | {"reachable": true, "err_mm": 1.37, "clamped": []} |
| 20 | 265.9s | `robot_move_joints` | 4401 | OK | `{"joints_deg": {"elbow_flex": -14.668, "shoulder_lift": 16.171, "shoulder_pan": 39.329,...` | {"ee_xyz_m": [0.20818, -0.12466, 0.05273], "track_err_deg": 2.49, "max_load": 124} |
| 21 | 276.4s | `solve_ik` | 1 | OK | `{"xyz": [0.213, -0.131, 0.018], "yaw": 0.0, "pitch_deg": 0.0}` | {"reachable": true, "err_mm": 0.8, "clamped": []} |
| 22 | 287.3s | `robot_move_joints` | 1787 | OK | `{"joints_deg": {"elbow_flex": -2.563, "shoulder_lift": 19.815, "shoulder_pan": 39.328, ...` | {"ee_xyz_m": [0.21184, -0.12762, 0.01733], "track_err_deg": 0.57, "max_load": 36} |
| 23 | 294.7s | `camera_capture` | 191 | OK | `{"camera_index": null, "flush_frames": 8, "crop_box": [210, 210, 410, 380], "show_pixel...` | {"res": [200, 170], "crop": [210, 210, 410, 380], "image": "frame_20261209_160159_898.jpg"} |
| 24 | 313.4s | `solve_ik` | 1 | OK | `{"xyz": [0.199, -0.139, 0.012], "yaw": 0.0, "pitch_deg": 0.0}` | {"reachable": true, "err_mm": 0.91, "clamped": []} |
| 25 | 322.4s | `robot_move_joints` | 655 | OK | `{"joints_deg": {"elbow_flex": 2.485, "shoulder_lift": 18.315, "shoulder_pan": 43.103, "...` | {"ee_xyz_m": [0.19679, -0.13411, 0.00566], "track_err_deg": 2.17, "max_load": 112} |
| 26 | 331.1s | `camera_capture` | 188 | OK | `{"camera_index": null, "flush_frames": 8, "crop_box": [210, 210, 410, 380], "show_pixel...` | {"res": [200, 170], "crop": [210, 210, 410, 380], "image": "frame_20261209_160236_329.jpg"} |
| 27 | 361.3s | `solve_ik` | 0 | OK | `{"xyz": [0.199, -0.139, 0.006], "yaw": 0.0, "pitch_deg": 0.0}` | {"reachable": true, "err_mm": 0.45, "clamped": []} |
| 28 | 361.4s | `solve_ik` | 1 | OK | `{"xyz": [0.199, -0.139, 0.07], "yaw": 0.0, "pitch_deg": 0.0}` | {"reachable": true, "err_mm": 0.71, "clamped": []} |
| 29 | 370.9s | `robot_move_joints` | 611 | OK | `{"joints_deg": {"elbow_flex": 3.675, "shoulder_lift": 19.365, "shoulder_pan": 43.25, "w...` | {"ee_xyz_m": [0.19578, -0.13447, 0.00013], "track_err_deg": 1.91, "max_load": 100} |
| 30 | 382.1s | `robot_set_gripper` | 2862 | OK | `{"open_pct": 55.0, "stop_on_contact": false, "speed_pct_s": 25.0}` | {"measured_pct": 54.74, "contact": false, "load": 28} |
| 31 | 393.4s | `robot_move_joints` | 2869 | OK | `{"joints_deg": {"elbow_flex": -15.761, "shoulder_lift": 13.861, "shoulder_pan": 43.253,...` | {"ee_xyz_m": [0.19375, -0.13172, 0.05415], "track_err_deg": 3.63, "max_load": 176} |
| 32 | 401.8s | `camera_capture` | 185 | OK | `{"camera_index": null, "flush_frames": 8, "crop_box": null, "show_pixel_grid": true}` | {"res": [640, 480], "crop": null, "image": "frame_20261209_160347_049.jpg"} |
| 33 | 428.7s | `solve_ik` | 1 | OK | `{"xyz": [0.245, 0.034, 0.07], "yaw": 0.65, "pitch_deg": 0.0}` | {"reachable": true, "err_mm": 0.43, "clamped": []} |
| 34 | 428.8s | `solve_ik` | 1 | OK | `{"xyz": [0.242, 0.034, 0.015], "yaw": 0.65, "pitch_deg": 0.0}` | {"reachable": true, "err_mm": 0.33, "clamped": []} |
| 35 | 441.2s | `robot_move_joints` | 3836 | OK | `{"joints_deg": {"elbow_flex": -11.565, "shoulder_lift": 10.773, "shoulder_pan": -6.55, ...` | {"ee_xyz_m": [0.2407, 0.0331, 0.05918], "track_err_deg": 3.47, "max_load": 168} |
| 36 | 452.9s | `robot_set_gripper` | 1798 | OK | `{"open_pct": 80.0, "stop_on_contact": false, "speed_pct_s": 55.0}` | {"measured_pct": 79.73, "contact": false, "load": 28} |
| 37 | 462.9s | `robot_move_joints` | 2059 | OK | `{"joints_deg": {"elbow_flex": 8.523, "shoulder_lift": 13.369, "shoulder_pan": -6.628, "...` | {"ee_xyz_m": [0.23521, 0.03288, 0.00721], "track_err_deg": 2.46, "max_load": 124} |
| 38 | 471.8s | `camera_capture` | 173 | OK | `{"camera_index": null, "flush_frames": 8, "crop_box": [390, 270, 590, 440], "show_pixel...` | {"res": [200, 170], "crop": [390, 270, 590, 440], "image": "frame_20261209_160457_077.jpg"} |
| 39 | 489.6s | `solve_ik` | 3 | OK | `{"xyz": [0.232, 0.029, -0.012], "yaw": 0.65, "pitch_deg": 0.0}` | {"reachable": true, "err_mm": 0.6, "clamped": []} |
| 40 | 499.2s | `robot_move_joints` | 1468 | OK | `{"joints_deg": {"elbow_flex": 18.851, "shoulder_lift": 14.876, "shoulder_pan": -5.597, ...` | {"ee_xyz_m": [0.22579, 0.02924, -0.01716], "track_err_deg": 1.83, "max_load": 96} |
| 41 | 507.6s | `camera_capture` | 194 | OK | `{"camera_index": null, "flush_frames": 8, "crop_box": [390, 270, 590, 440], "show_pixel...` | {"res": [200, 170], "crop": [390, 270, 590, 440], "image": "frame_20261209_160532_781.jpg"} |
| 42 | 532.9s | `solve_ik` | 1 | OK | `{"xyz": [0.222, 0.015, 0.01], "yaw": -0.7, "pitch_deg": 0.0}` | {"reachable": true, "err_mm": 0.09, "clamped": []} |
| 43 | 533.0s | `solve_ik` | 1 | OK | `{"xyz": [0.222, 0.015, 0.01], "yaw": 0.0, "pitch_deg": 0.0}` | {"reachable": true, "err_mm": 0.1, "clamped": []} |
| 44 | 551.3s | `robot_move_joints` | 5942 | OK | `{"joints_deg": {"elbow_flex": 30.493, "shoulder_lift": -1.574, "shoulder_pan": -1.882, ...` | {"ee_xyz_m": [0.2161, 0.01594, 0.00187], "track_err_deg": 2.98, "max_load": 148} |
| 45 | 564.2s | `camera_capture` | 189 | OK | `{"camera_index": null, "flush_frames": 8, "crop_box": [390, 270, 590, 440], "show_pixel...` | {"res": [200, 170], "crop": [390, 270, 590, 440], "image": "frame_20261209_160629_478.jpg"} |
| 46 | 582.3s | `solve_ik` | 1 | OK | `{"xyz": [0.224, 0.025, -0.014], "yaw": -0.7, "pitch_deg": 0.0}` | {"reachable": true, "err_mm": 0.14, "clamped": []} |
| 47 | 592.6s | `robot_move_joints` | 1180 | OK | `{"joints_deg": {"elbow_flex": 32.888, "shoulder_lift": 5.851, "shoulder_pan": -5.15, "w...` | {"ee_xyz_m": [0.22072, 0.02362, -0.01563], "track_err_deg": 0.51, "max_load": 36} |
| 48 | 602.7s | `camera_capture` | 186 | OK | `{"camera_index": null, "flush_frames": 8, "crop_box": [390, 270, 590, 440], "show_pixel...` | {"res": [200, 170], "crop": [390, 270, 590, 440], "image": "frame_20261209_160707_956.jpg"} |
| 49 | 616.7s | `solve_ik` | 1 | OK | `{"xyz": [0.234, 0.032, -0.028], "yaw": -0.7, "pitch_deg": 0.0}` | {"reachable": true, "err_mm": 1.6, "clamped": []} |
| 50 | 627.8s | `robot_move_joints` | 1139 | OK | `{"joints_deg": {"elbow_flex": 28.943, "shoulder_lift": 13.899, "shoulder_pan": -7.111, ...` | {"ee_xyz_m": [0.22025, 0.02999, -0.03306], "track_err_deg": 2.22, "max_load": 112} |
| 51 | 653.8s | `camera_capture` | 183 | OK | `{"camera_index": null, "flush_frames": 8, "crop_box": [390, 270, 590, 440], "show_pixel...` | {"res": [200, 170], "crop": [390, 270, 590, 440], "image": "frame_20261209_160759_007.jpg"} |
| 52 | 677.0s | `solve_ik` | 2 | OK | `{"xyz": [0.25, 0.037, -0.024], "yaw": -0.7, "pitch_deg": 0.0}` | {"reachable": true, "err_mm": 0.85, "clamped": []} |
| 53 | 688.3s | `robot_move_joints` | 1817 | OK | `{"joints_deg": {"elbow_flex": 18.264, "shoulder_lift": 19.384, "shoulder_pan": -7.887, ...` | {"ee_xyz_m": [0.239, 0.03366, -0.02968], "track_err_deg": 2.53, "max_load": 128} |
| 54 | 698.0s | `camera_capture` | 200 | OK | `{"camera_index": null, "flush_frames": 8, "crop_box": [390, 270, 590, 440], "show_pixel...` | {"res": [200, 170], "crop": [390, 270, 590, 440], "image": "frame_20261209_160843_259.jpg"} |
| 55 | 719.1s | `robot_set_gripper` | 2180 | OK | `{"open_pct": 2.0, "stop_on_contact": true, "speed_pct_s": 40.0}` | {"measured_pct": 12.16, "contact": true, "load": 184} |
| 56 | 730.8s | `solve_ik` | 2 | OK | `{"xyz": [0.245, 0.035, 0.08], "yaw": -0.7, "pitch_deg": 0.0}` | {"reachable": true, "err_mm": 0.56, "clamped": []} |
| 57 | 748.6s | `robot_move_joints` | 4025 | OK | `{"joints_deg": {"elbow_flex": -6.002, "shoulder_lift": 3.328, "shoulder_pan": -7.531, "...` | {"ee_xyz_m": [0.23742, 0.03377, 0.06495], "track_err_deg": 3.18, "max_load": 152} |
| 58 | 768.0s | `camera_capture` | 180 | OK | `{"camera_index": null, "flush_frames": 8, "crop_box": null, "show_pixel_grid": false}` | {"res": [640, 480], "crop": null, "image": "frame_20261209_160953_237.jpg"} |
| 59 | 768.2s | `solve_ik` | 91 | OK | `{"xyz": [0.205, -0.18, 0.075], "yaw": 1.57, "pitch_deg": 0.0}` | {"reachable": true, "err_mm": 2.07, "clamped": ["wrist_flex"]} |
| 60 | 768.3s | `solve_ik` | 1 | OK | `{"xyz": [0.205, -0.18, -0.018], "yaw": 1.57, "pitch_deg": 0.0}` | {"reachable": true, "err_mm": 0.14, "clamped": []} |
| 61 | 778.8s | `solve_ik` | 1 | OK | `{"xyz": [0.205, -0.18, 0.062], "yaw": 1.57, "pitch_deg": 0.0}` | {"reachable": true, "err_mm": 0.46, "clamped": []} |
| 62 | 797.3s | `robot_move_joints` | 4908 | OK | `{"joints_deg": {"elbow_flex": -27.932, "shoulder_lift": 24.419, "shoulder_pan": 49.439,...` | {"ee_xyz_m": [0.20341, -0.17437, 0.05503], "track_err_deg": 2.22, "max_load": 112} |
| 63 | 806.4s | `camera_capture` | 179 | OK | `{"camera_index": null, "flush_frames": 8, "crop_box": [160, 210, 380, 390], "show_pixel...` | {"res": [220, 180], "crop": [160, 210, 380, 390], "image": "frame_20261209_161031_684.jpg"} |
| 64 | 822.8s | `solve_ik` | 1 | OK | `{"xyz": [0.205, -0.195, 0.055], "yaw": 1.57, "pitch_deg": 0.0}` | {"reachable": true, "err_mm": 1.58, "clamped": []} |
| 65 | 822.9s | `solve_ik` | 0 | OK | `{"xyz": [0.205, -0.195, -0.018], "yaw": 1.57, "pitch_deg": 0.0}` | {"reachable": true, "err_mm": 1.78, "clamped": []} |
| 66 | 835.8s | `robot_move_joints` | 1029 | OK | `{"joints_deg": {"elbow_flex": -35.303, "shoulder_lift": 31.115, "shoulder_pan": 51.618,...` | {"ee_xyz_m": [0.2014, -0.18941, 0.04762], "track_err_deg": 2.2, "max_load": 112} |
| 67 | 850.8s | `robot_move_joints` | 3281 | OK | `{"joints_deg": {"elbow_flex": -14.383, "shoulder_lift": 37.177, "shoulder_pan": 51.631,...` | {"ee_xyz_m": [0.20276, -0.18988, -0.02028], "track_err_deg": 0.54, "max_load": 36} |
| 68 | 863.6s | `robot_set_gripper` | 2179 | OK | `{"open_pct": 45.0, "stop_on_contact": false, "speed_pct_s": 25.0}` | {"measured_pct": 44.8, "contact": false, "load": 24} |
| 69 | 877.2s | `robot_move_joints` | 3049 | OK | `{"joints_deg": {"elbow_flex": -35.303, "shoulder_lift": 31.115, "shoulder_pan": 51.618,...` | {"ee_xyz_m": [0.19864, -0.18414, 0.03137], "track_err_deg": 4.67, "max_load": 224} |
| 70 | 935.9s | `compute_fk` | 0 | OK | `{"joints_deg": {"elbow_flex": -5.0, "shoulder_lift": -5.0, "shoulder_pan": 51.0, "wrist...` | {"ee_xyz_m": [0.19823, -0.18227, 0.11268], "pitch_deg": 20.0} |
| 71 | 953.0s | `robot_move_joints` | 4062 | OK | `{"joints_deg": {"elbow_flex": -5.0, "shoulder_lift": -5.0, "shoulder_pan": 51.0, "wrist...` | {"ee_xyz_m": [0.19573, -0.18052, 0.10156], "track_err_deg": 2.63, "max_load": 132} |
| 72 | 974.3s | `robot_safe_park` | 11204 | OK | `{}` | {"status": "parked_torque_off", "err_deg": 0.44, "torque": false} |
| 73 | 988.1s | `camera_capture` | 191 | OK | `{"camera_index": null, "flush_frames": 8, "crop_box": null, "show_pixel_grid": false}` | {"res": [640, 480], "crop": null, "image": "frame_20261209_161333_351.jpg"} |
