import torch
import numpy as np
import time

# 作成済みのクラスと、実行デバイスをインポート
from othello import OthelloEnv
from model import OthelloDQN

# macOS (M1/M2/M3) のGPU (mps) または CPU を自動選択
device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
print(f"Using device: {device}")


# --- 状態を前処理する関数 (train.pyからコピー) ---
def preprocess_state(board, player):
    """
    (8, 8) のNumpy配列を、モデル入力用の (2, 8, 8) Torchテンソルに変換する
    """
    opponent = -player
    # チャンネル1: 自分の石 (playerの石を1, それ以外を0)
    my_stones = (board == player).astype(np.float32)
    # チャンネル2: 相手の石 (opponentの石を1, それ以外を0)
    opponent_stones = (board == opponent).astype(np.float32)
    
    # (2, 8, 8) の形状にする
    state_tensor = np.stack([my_stones, opponent_stones], axis=0)
    
    # Torchテンソルに変換し、バッチ次元 (1) を追加 -> (1, 2, 8, 8)
    return torch.from_numpy(state_tensor).unsqueeze(0).to(device)
# --- ------------------------------------- ---


def get_ai_action(model, state, valid_moves_mask):
    """
    学習済みモデルを使って、最善の手（Q値が最大）を決定する。
    (学習時と違い、ランダムな探索(ε)は行わない)
    """
    # 勾配計算をオフにして、純粋な推論モードで実行
    with torch.no_grad():
        # 1. モデルに状態を入力し、64マス全てのQ値を取得
        # model(state) は (1, 64) の形状
        q_values = model(state)[0] # (64) の形状にする
        
        # 2. 合法手 (mask=True) 以外のQ値を-infinityにして、選ばれないようにする
        q_values[~valid_moves_mask] = -float('inf')
        
        # 3. Q値が最大となるインデックス (0〜63) を取得
        action_idx = q_values.argmax().item()

    # 4. (r, c) 形式に変換
    r = action_idx // 8 # 8x8 の盤面サイズで割った商
    c = action_idx % 8  # 8x8 の盤面サイズで割った余り
    
    return (r, c)

def main():
    # 1. 環境とモデルの準備
    env = OthelloEnv()
    model = OthelloDQN().to(device) # モデルの器を作成
    
    # 2. 学習済みモデルの読み込み
    model_path = "othello_dqn_model.pth"
    try:
        # 保存した「重み(state_dict)」を読み込む
        model.load_state_dict(torch.load(model_path, map_location=device))
    except FileNotFoundError:
        print(f"エラー: モデルファイル '{model_path}' が見つかりません。")
        print("先に train.py を実行してモデルを学習・保存してください。")
        return
        
    # モデルを「評価モード」に設定 (Dropoutなどを無効化)
    model.eval() 
    
    print("--- オセロ対戦 (あなた vs DQN AI) ---")
    
    # プレイヤーが先手(1)か後手(-1)かを選択
    human_player = None
    while human_player not in ['1', '-1']:
        human_player = input("あなたがプレイする番を選んでください (1: 先手/黒, -1: 後手/白): ")
    human_player = int(human_player)
    
    if human_player == 1:
        print("あなたが先手 (B: 黒) です。AIは後手 (W: 白) です。")
    else:
        print("AIが先手 (B: 黒) です。あなたは後手 (W: 白) です。")
        
    # ゲーム開始
    board = env.reset()
    env.render() # 初期盤面の表示

    done = False
    
    while not done:
        current_player = env.current_player
        
        # 現プレイヤーの合法手を取得
        valid_moves, mask = env.get_valid_moves(current_player)
        
        if not valid_moves:
            # 合法手がない場合はパス
            print(f"プレイヤー {current_player} ('B' if current_player==1 else 'W') はパスします。")
            board, reward, done = env.step(None) # パスを実行
            
            if done: # パスした結果、ゲーム終了かチェック
                break
            env.render() # パス後の盤面を表示
            continue # ターンを交代してループ続行
        
        # --- プレイヤーに応じて行動を決定 ---
        
        if current_player == human_player:
            # --- あなた (人間) のターン ---
            print(f"あなたの番です (B={np.sum(board == 1)}, W={np.sum(board == -1)})")
            print(f"置ける場所: {valid_moves}")
            
            move = None
            while True:
                try:
                    # '2,3' のような入力を待つ
                    r_str, c_str = input("置く場所を '行,列' (例: 2,3) で入力してください: ").split(',')
                    r, c = int(r_str.strip()), int(c_str.strip())
                    
                    if (r, c) in valid_moves:
                        move = (r, c)
                        break # 正しい入力
                    else:
                        print("エラー: その場所には置けません。")
                except ValueError:
                    print("エラー: '行,列' (例: 2,3) の形式で入力してください。")
            
            action = move
            
        else:
            # --- AI (DQN) のターン ---
            print(f"AIのターン... (B={np.sum(board == 1)}, W={np.sum(board == -1)})")
            # 1. 現在の盤面をAIの入力形式に変換
            state_tensor = preprocess_state(board, current_player)
            
            # 2. AIに行動を決定させる
            action = get_ai_action(model, state_tensor, mask)
            
            time.sleep(1) # AIが考えているように見せる (任意)
            print(f"AIは {action} に置きました。")
        
        # --- 行動の実行と描画 ---
        board, reward, done = env.step(action)
        env.render() # 行動後の盤面を表示
        
        if done:
            break # ゲーム終了
    
    # --- ゲーム終了後の結果発表 ---
    print("--- ゲーム終了 ---")
    player1_stones = np.sum(env.board == 1) # 黒の石
    player2_stones = np.sum(env.board == -1) # 白の石
    print(f"最終結果: 黒(1): {player1_stones}  vs  白(-1): {player2_stones}")
    
    _, winner = env.check_game_over() # (done, winner)
    
    if winner == 0:
        print("引き分けです。")
    elif winner == human_player:
        print("🎉 おめでとうございます！ あなたの勝ちです！")
    else:
        print("😥 AIの勝ちです。")

# このファイルが直接実行された時だけ main() を呼び出す
if __name__ == "__main__":
    main()