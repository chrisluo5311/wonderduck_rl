# WonderDuck 坐站策略：起立前傾強化（草稿）

狀態：第 1 段（0 到 6000 次）訓練不合格，策略學成用頭撐地。原因、第 5 和第 6 項改動，以及新的訓練方式見 [第 1 段分析](wonderduck_sitstand_seg1_findings.md)。以下是訓練前寫的前四項說明。任務是 `Mjlab-SitStand-Flat-Wonderduck`。

## 要解決的問題

原廠策略在真機起立約 0.5 秒時前傾 7 到 8.5 度，並把 `neck_pitch` 目標命令到 -142 至 -161 度。下限是 -130 度，所以頭往下砸，鴨子跟著前倒。

## 改了什麼

設定在 `src/mjlab_microduck/wonderduck/tasks/sitstand_rise_hardening.py`，計算函式在同資料夾的 `sitstand_terms.py`，`wonderduck_sitstand_env_cfg.py` 只多一行呼叫。

| 改動 | 開關（設 0 關閉） | 內容 | 課程（iteration） |
|---|---|---|---|
| 1. 目標越界懲罰 | `SITSTAND_TARGET_LIMIT_PENALTY` | 懲罰夾限前的目標超出關節極限的弧度。頭頸寬限 0.05 rad，腿寬限 0.3 rad | 頭頸 -0.25 → -1 @1000 → -2 @2000 → -4 @3000，腿 -0.1 → -0.25 @1000 → -0.5 @2000 |
| 2. 起立前踢 | `SITSTAND_RISE_TIP` | 站立指令後 0.1 到 0.8 秒內，隨機給軀幹俯仰角速度或前進速度，其中 20% 反向 | 0 → 1 rad/s 或 0.1 m/s @3000 → 1.75 或 0.175 @4000 → 2.5 或 0.25 @5000 |
| 3. 關節零位偏差 | `SITSTAND_ZERO_OFFSET` | 髖俯仰、膝、踝的零位偏差加大，每次重置重抽 | ±0.015 rad → 0.03 @2000 → 0.05 @3000 → 0.08 @4000 |
| 4. 起立頭部偏離懲罰 | `SITSTAND_RISE_HEAD_PENALTY` | 起立期間 `neck_pitch` 和 `head_pitch` 的目標離頭部指令超過 0.5 rad 才扣分 | 0 → -0.5 @2000 → -1 @3000 |

預設全開。數值都是該檔案裡的具名常數。六個開關（含後來的第 5、6 項）全關時，設定和原版逐字相同。例如只關第 4 項：

```bash
SITSTAND_RISE_HEAD_PENALTY=0 uv run train Mjlab-SitStand-Flat-Wonderduck --env.scene.num-envs 4096
```

### 為什麼這樣選

- **腿和頭分開處理。** 原廠策略在正常起立時，髖側擺和膝的目標也會越界 0.5 到 0.9 rad，因為低增益舵機要靠目標偏移出力。腿若零寬限，可能連站起來的力量都罰掉。
- **沒有沿用 `push_by_setting_velocity`。** 它沒有起立階段的判斷，而且以世界座標推，但重置時朝向是隨機的，所以推的方向不會固定是前方。新事件改用軀幹座標。
- **零位偏差用 mjlab 的 `encoder_bias`。** 它同時作用在觀測和位置目標，等於真正的舵機零位誤差。
- **沒有用 `randomize_servo_joints_uniform`。** 它是把關節重置到隨機姿勢，不是零位偏差。
- **沒有用 `randomize_imu_orientation`。** 上游註解說明它在 mjlab 1.3.0 已無效。配方現有的觀測層 IMU 偏差（最多 6 度）保留不動。放大到 12 度時，前傾只多一點，卻有個體翻倒。
- **沒有加質心前移。** 前移 0 到 30 mm 幾乎不改變前傾。配方原有的 ±15 mm 保留。
- **第 4 項有必要。** 第 1 項只管 -130 度以外，策略仍可把頭砸到 -130 度。
- **所有課程在 5000 前結束。** 配方從 6000 開始縮小探索噪聲，到 12000 縮到 0.052 rad，新擾動要在那之前就位。

## 量測結果

用原廠 ONNX 在訓練環境跑，隨機化開到課程最終強度，頭部指令固定為 0。「砸頭」指起立 1 秒內頸部目標低於 -130 度。除了標明的以外，每組 128 次起立。

| 條件 | 0.5 秒前傾 中位 / p90 / 最大（度） | 砸頭比例 |
|---|---|---|
| 原配方 | 4.6 / 7.1 / 9.5 | 2% |
| 質心前移 0 到 30 mm（64 次） | 4.3 / 7.2 / 10.8 | 6% |
| 零位偏差 ±0.06 rad | 5.2 / 8.4 / 10.7 | 5% |
| 零位偏差 ±0.08 rad（採用） | 5.5 / 8.4 / 11.5 | 9% |
| 零位偏差 ±0.10 rad | 5.6 / 9.0 / 12.8 | 9% |
| 0.30 秒前踢 1 rad/s（64 次） | 6.7 / 9.2 / 11.9 | 36% |
| 0.30 秒前踢 2 rad/s（64 次） | 7.6 / 12.0 / 16.2 | 81% |
| 0.30 秒前踢 0.2 m/s（64 次） | 7.9 / 11.9 / 15.3 | 81% |
| 新配方最終強度 | 5.1 / 9.8 / 16.7 | 見下 |

新配方最終強度下，55% 的起立被踢到，14% 被踢兩次以上。被踢的有 28% 砸頭，沒被踢的有 7%。原廠策略仍有 94% 站起來，所以難度沒有高到做不到。

新增項目分得出好壞。起立第一秒的平均每步扣分如下：

| 項目 | 正常起立 | 砸頭的起立 |
|---|---|---|
| 頭頸越界 | 0.000 | -0.219（單步最重 -4.21） |
| 頭部偏離 | -0.011 | -0.609（單步最重 -3.47） |
| 腿越界 | -0.023 | -0.026 |

## 驗證範圍

在這台 Mac 的 CPU 上實際執行過：

- 訓練版和 play 版設定都能匯入，環境能建立。
- 新增測試和既有的 `tests/test_sitstand_fallback.py` 全部通過。環境裡沒有 pytest，所以是直接呼叫測試函式。
- 32 個環境、2 個 iteration 的冒煙訓練，沒有 NaN 終止。
- 從 `model_1.pt` 續訓 1 個 iteration，再匯出 ONNX。輸入 61、輸出 14，與原廠相同。

沒有驗證：訓練後的行為、GPU 上的速度和記憶體、Colab、真機。

## 正式訓練

```bash
uv run train Mjlab-SitStand-Flat-Wonderduck --env.scene.num-envs 4096
```

- 配方上限是 60000 iterations。課程在 5000 前走完，探索噪聲到 12000 縮完，所以 12000 之前的檢查點都不算定型。建議從 12000 起評估，夠好就停。
- 要延後噪聲縮小，可設 `TRAINING_REFINEMENT_START_ITERATION`，預設 6000。
- 不建議從零訓練。改用 `scripts/sitstand_init_from_onnx.py` 以原廠 actor 為起點。

### Colab 需要什麼

- NVIDIA GPU 執行階段。Python 要 3.12，由 `uv` 依 `uv.lock` 安裝 torch 2.9.1、mjlab 1.3.0、warp-lang 1.12.0 等套件。
- 安裝時要能連到 GitHub，因為 `better-actuator-models` 來自 git。
- 這個分支還沒推送，所以要先推送，或把整個 repo 打包上傳。
- 紀錄用 TensorBoard，不需要 wandb 帳號。
- 先跑小測試，再從輸出的 `Iteration time` 推估總時間。顯示記憶體不足就調低 `--env.scene.num-envs`。

```bash
pip install uv && uv sync
uv run train Mjlab-SitStand-Flat-Wonderduck --env.scene.num-envs 4096 --agent.max-iterations 20
```

### 存檔、續訓、匯出

- 每 250 iterations 存一次 `logs/rsl_rl/wonderduck_sitstand/<時間>_sitstand/model_<N>.pt`，每個約 4.6 MB。Colab 斷線會清空磁碟，`logs` 要放到 Google Drive，例如先建立符號連結。
- 續訓會接回 iteration 和課程進度。`--agent.max-iterations` 是「再跑幾個」，不是總數。續訓時所有開關和 `TRAINING_REFINEMENT_START_ITERATION` 要和原本一樣。

```bash
uv run train Mjlab-SitStand-Flat-Wonderduck --env.scene.num-envs 4096 \
  --init-checkpoint /path/to/model_N.pt --agent.max-iterations <剩餘數量>

uv run scripts/export.py Mjlab-SitStand-Flat-Wonderduck \
  --checkpoint-file /path/to/model_N.pt --onnx-file sitstand.onnx
```

## 風險

- 權重和幅度是用原廠策略校準的，沒有訓練結果佐證。
- 策略可能改成起立時預先後仰。20% 反向踢和一半不受擾動的起立是為了壓低這個傾向，但要看訓練結果。
- 限制頭部會拿走一種平衡手段，被踢後的站穩率可能下降。若發生，先關第 4 項比較。
- 真機前傾的根因還不清楚。零位偏差能讓模擬前傾到類似角度，不代表真機就是這個原因。
- `action_rate_l2` 其實也含未夾限的原始動作變化率，所以越界目標不是完全免費。只有停在越界處不動時才免費。
- TensorBoard 的 `sagittal_zero_offset_range` 永遠顯示 0，因為現有的課程函式只記錄單一數值。`rise_forward_tip_range` 顯示的是觸發機率。

訓練時留意 `Episode_Reward/head_target_over_limit` 和 `Episode_Reward/rise_head_excursion`，兩者都應該是負值，並逐漸接近 0。
