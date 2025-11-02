import torch
import numpy as np
import time
import os

# 既存の環境とモデルの定義をインポート
from othello import OthelloEnv
from model import OthelloDQN_ViT # ViTモデルの定義をインポート

# GPU (mps) または CPU を自動選択
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Using device: {device}")


def preprocess_state(board, player):
    """
    (8, 8) のNumpy配列を、モデル入力用の (2, 8, 8) Torchテンソルに変換する
    (train.py と同じ関数)
    """
    opponent = -player
    my_stones = (board == player).astype(np.float32)
    opponent_stones = (board == opponent).astype(np.float32)
    state_tensor = np.stack([my_stones, opponent_stones], axis=0)
    return torch.from_numpy(state_tensor).unsqueeze(0).to(device)


def get_ai_action(model, state, valid_moves_mask):
    """
    学習済みモデルを使って、最善の手（Q値が最大）を決定する。
    (ε=0 の本気モード)
    """
    with torch.no_grad():
        q_values = model(state)[0]
        q_values[~valid_moves_mask] = -float('inf')
        action_idx = q_values.argmax().item()

    r = action_idx // 8
    c = action_idx % 8
    
    return (r, c)

def main():
    # --- 1. モデルのファイルパスを定義 ---
    MODEL_DIR = "model"
    # プレイヤー1 (先手・黒) : 最強AI
    MODEL_A_PATH = os.path.join(MODEL_DIR, "othello_dqn_checkpoint2.pth") 
    # プレイヤー2 (後手・白) : 最弱AI
    MODEL_B_PATH = os.path.join(MODEL_DIR, "othello_dqn_checkpoint.pth")

    # --- 2. モデルの器を作成 ---
    # (注意: othello_dqn_checkpoint2.pth と othello_dqn_checkpoint.pth が ViT モデルで学習された前提)
    model_a = OthelloDQN_ViT().to(device)
    model_b = OthelloDQN_ViT().to(device)

    # --- 3. 学習済みモデルの重みを読み込む ---
    try:
        # 最強AI (A) の読み込み
        checkpoint_a = torch.load(MODEL_A_PATH, map_location=device)
        model_a.load_state_dict(checkpoint_a['model_state_dict'])
        print(f"最強モデル (A) を '{MODEL_A_PATH}' から読み込みました。")
        
        # 最弱AI (B) の読み込み
        checkpoint_b = torch.load(MODEL_B_PATH, map_location=device)
        model_b.load_state_dict(checkpoint_b['model_state_dict'])
        print(f"最弱モデル (B) を '{MODEL_B_PATH}' から読み込みました。")
        
    except FileNotFoundError as e:
        print(f"エラー: モデルファイルが見つかりません。{e}")
        print(f"'{MODEL_DIR}' フォルダ内に othello_dqn_checkpoint2.pth と othello_dqn_checkpoint.pth が存在するか確認してください。")
        return
    except KeyError:
        print("エラー: チェックポイントの形式が正しくありません。")
        print("'model_state_dict' が含まれるファイルか確認してください。")
        return

    # 両方のモデルを「評価モード」に設定
    model_a.eval()
    model_b.eval()
    
    # --- 4. ゲーム環境の準備 ---
    env = OthelloEnv()
    board = env.reset()
    env.render() # 初期盤面の表示
    
    print("--- 対戦開始！ (P1: 最強AI vs P2: 最弱AI) ---")
    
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
        
        # --- 5. AIに行動を決定させる ---
        
        # 現在の盤面をAIの入力形式に変換
        state_tensor = preprocess_state(board, current_player)
        
        if current_player == 1:
            # --- プレイヤー1 (最強AI) のターン ---
            print(f"最強AI (A) [黒] のターン...")
            action = get_ai_action(model_a, state_tensor, mask)
            print(f"AI (A) は {action} に置きました。")
        
        else:
            # --- プレイヤー2 (最弱AI) のターン ---
            print(f"最弱AI (B) [白] のターン...")
            action = get_ai_action(model_b, state_tensor, mask)
            print(f"AI (B) は {action} に置きました。")
        
        # AIが考えているように見せる (1秒待機)
        time.sleep(1)
        
        # --- 6. 行動の実行と描画 ---
        board, reward, done = env.step(action)
        env.render() # 行動後の盤面を表示
        
        if done:
            break # ゲーム終了
    
    # --- 7. ゲーム終了後の結果発表 ---
    print("--- ゲーム終了 ---")
    player1_stones = np.sum(env.board == 1) # 黒の石
    player2_stones = np.sum(env.board == -1) # 白の石
    print(f"最終結果: 最強AI(A) [黒]: {player1_stones}  vs  最弱AI(B) [白]: {player2_stones}")
    
    _, winner = env.check_game_over() # (done, winner)
    
    if winner == 0:
        print("引き分けです。")
    elif winner == 1:
        print("🎉 順当に、最強AI (A) の勝ちです！")
    elif winner == -1:
        print("😥 まさかの、最弱AI (B) の勝ちです！")


# このファイルが直接実行された時だけ main() を呼び出す
if __name__ == "__main__":
    main()