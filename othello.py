import numpy as np
class OthelloEnv:
    """
    オセロのゲーム環境を管理するクラス。
    - 盤面 (Board)
    - 合法手の判定 (Valid Moves)
    - 石の配置と反転 (Step)
    - 報酬の計算 (Reward)
    - プレイヤー: 1 (先手/黒), -1 (後手/白)
    """
    def __init__(self):
        self.board_size = 8
        # 8方向（上下左右、斜め）のベクトル
        self.DIRECTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
        self.reset()

    def reset(self):
        """ボードを初期状態に戻す"""
        self.board = np.zeros((self.board_size, self.board_size), dtype=int)
        # 初期配置
        self.board[3, 3] = 1  # プレイヤー 1 (黒)
        self.board[4, 4] = 1
        self.board[3, 4] = -1 # プレイヤー -1 (白)
        self.board[4, 3] = -1
        self.current_player = 1 # 常にプレイヤー1からスタート
        return self.get_state()

    def get_state(self):
        """現在の盤面を返す"""
        return self.board

    def get_valid_moves(self, player):
        """
        指定されたプレイヤーの合法手（置ける場所）のリストと、
        DQNの出力（64マス）に対応するboolのマスクを返す。
        """
        valid_moves = []
        mask = np.zeros(64, dtype=bool) # 64マス (8x8) のマスク
        
        for r in range(self.board_size):
            for c in range(self.board_size):
                if self.board[r, c] != 0: # 既に石が置かれている
                    continue
                
                # この (r, c) が合法手か、8方向すべてをチェック
                for dr, dc in self.DIRECTIONS:
                    if self._is_valid_direction(r, c, dr, dc, player):
                        valid_moves.append((r, c))
                        mask[r * self.board_size + c] = True
                        break # 合法手だと分かれば他の方向のチェックは不要
        
        return valid_moves, mask

    def _is_valid_direction(self, r, c, dr, dc, player):
        """(r, c) に player が石を置いた時、(dr, dc) 方向に反転できるかチェック"""
        opponent = -player
        nr, nc = r + dr, c + dc # 1つ隣のマス

        # 1. 隣が相手の石でなければ、その方向は無効
        if not (0 <= nr < self.board_size and 0 <= nc < self.board_size and self.board[nr, nc] == opponent):
            return False

        # 2. 相手の石が続いた後、自分の石で終端できるかチェック
        while 0 <= nr < self.board_size and 0 <= nc < self.board_size:
            if self.board[nr, nc] == 0: # 空白マスに当たったら無効
                return False
            if self.board[nr, nc] == player: # 自分の石で挟めたら有効
                return True
            
            # 相手の石なら、さらに1つ進む
            nr, nc = nr + dr, nc + dc
        
        return False # 盤面の端まで自分の石が見つからなかったら無効

    def step(self, action):
        """
        AIの行動 (action) を実行し、環境を次に進める。
        action: (r, c) のタプル, またはパスの場合は None
        """
        
        # 1. パスの場合 (合法手が無い場合)
        if action is None:
            self.current_player = -self.current_player # ターンを相手に渡す
            return self.get_state(), 0, False # (次の状態, 報酬, 終了フラグ)

        r, c = action
        
        # 2. 石を置き、反転させる
        self.board[r, c] = self.current_player
        self._flip_stones(r, c, self.current_player)

        # 3. プレイヤーを交代
        self.current_player = -self.current_player

        # 4. ゲーム終了判定
        done, winner = self.check_game_over()
        
        reward = 0
        if done:
            if winner == 1:
                reward = 1  # プレイヤー1の勝ち
            elif winner == -1:
                reward = -1 # プレイヤー-1の勝ち
            # 引き分けの場合は reward = 0
        
        return self.get_state(), reward, done

    def _flip_stones(self, r, c, player):
        """(r, c) に置いた石によって反転する石をすべて反転させる"""
        opponent = -player
        for dr, dc in self.DIRECTIONS:
            # この方向に反転できるか、再度チェック
            if not self._is_valid_direction(r, c, dr, dc, player):
                continue
            
            # 反転処理
            nr, nc = r + dr, c + dc
            while self.board[nr, nc] == opponent:
                self.board[nr, nc] = player # 相手の石を自分の石に
                nr, nc = nr + dr, nc + dc

    def check_game_over(self):
        """
        ゲームが終了したか判定する。
        戻り値: (done: bool, winner: int (1, -1, 0=draw))
        """
        # 両方のプレイヤーが合法手を持っているかチェック
        player1_moves, _ = self.get_valid_moves(1)
        player2_moves, _ = self.get_valid_moves(-1)
        
        # 2人とも置く場所がなければゲーム終了
        if not player1_moves and not player2_moves:
            player1_stones = np.sum(self.board == 1)
            player2_stones = np.sum(self.board == -1)
            
            if player1_stones > player2_stones:
                winner = 1
            elif player2_stones > player1_stones:
                winner = -1
            else:
                winner = 0 # 引き分け
            return True, winner
        
        return False, 0 # ゲーム続行

    def render(self):
        """(任意) デバッグ用に盤面をコンソールに表示する"""
        print("  0 1 2 3 4 5 6 7")
        print("-------------------")
        for i, row in enumerate(self.board):
            print(f"{i}|", end="")
            for cell in row:
                if cell == 1:
                    print(" B", end="") # Black
                elif cell == -1:
                    print(" W", end="") # White
                else:
                    print(" .", end="")
            print()
        print("-------------------")