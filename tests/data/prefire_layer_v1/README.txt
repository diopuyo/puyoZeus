手ごとに撃てる量の列 (live) の試験ベクトル。1 行 = 1 つの行の 1 つの側。
board_13x6: confirmed_board を np.int8 で行優先に平らにした 78 個 (b3_state.SideState.board と同じ並び)。
queue: 見えている組の色 (手 a,b, NEXT a,b[, 画面の NEXT2 a,b])。
search_scores / search_chains: b3_search_py(board, queue, [1,2,3,4,5], 組の数, 16, False, 0, []) の 1..組の数 手以内の最大得点と連鎖数。
盤と組で 5 色以上見えたら探しをせず null (h_known と h_age だけ入る)。
h_oj_k = floor(search_scores[k-1] / rate)、rate = compute_effective_rate(max(elapsed_first_move, 0), from_first_move=True)。
h_net_k = h_oj_k - sl_pending、h_kfire / h_ksuff は 2 連鎖以上 (かつ予告以上) を撃てる最初の手 (無ければ 4)、h_age = 最後に置いてからの秒。
