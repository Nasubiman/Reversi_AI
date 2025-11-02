import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import random
import math
from collections import namedtuple, deque
from tqdm import tqdm # 進捗バーを表示するため
import os

# 作成したカスタムクラスをインポート
from othello import OthelloEnv
from model import OthelloDQN_ViT

# GPUが使えるか確認
device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
print(f"Using device: {device}")

# --- 1. リプレイバッファ (経験の記憶庫) ---

# 1回の「経験」を保存するための名前付きタプル
Transition = namedtuple('Transition', ('state', 'action', 'next_state', 'reward', 'done'))

class ReplayMemory(object):
    """
    DQNの経験（(s, a, r, s', done)）を保存するためのバッファ
    """
    def __init__(self, capacity):
        # dequeは指定した最大容量を超えると、古いものから自動的に削除される
        self.memory = deque([], maxlen=capacity)

    def push(self, *args):
        """経験をメモリに保存する"""
        self.memory.append(Transition(*args))

    def sample(self, batch_size):
        """メモリから指定されたバッチサイズ分、ランダムに経験を取り出す"""
        return random.sample(self.memory, batch_size)

    def __len__(self):
        """現在のメモリサイズを返す"""
        return len(self.memory)

# --- 2. ハイパーパラメータ設定 ---

BATCH_SIZE = 32       # 1回の学習で使うデータ数
GAMMA = 0.99           # 将来の報酬の割引率
EPS_START = 0.9       # ε-greedy法の初期ε値 (90%はランダム)
EPS_END = 0.05         # 最終的なε値
EPS_DECAY = 5000       # ε値を減衰させる速さ (このステップ数をかけてEPS_ENDに近づく)
TARGET_UPDATE = 10     # ターゲットネットワークを更新する頻度 (エピソードごと)
MEMORY_SIZE = 10000    # リプレイバッファの最大容量
NUM_EPISODES = 500     # 学習するゲームの総数 (最初は小さくしてテスト)
BOARD_SIZE = 8
ACTION_SIZE = BOARD_SIZE * BOARD_SIZE # 64

MODEL_DIR = "model"
# 保存先ディレクトリが存在しない場合は作成する
os.makedirs(MODEL_DIR, exist_ok=True)


CHECKPOINT_PATH = os.path.join(MODEL_DIR, "othello_dqn_checkpoint5.pth")

# --- 3. モデル、オプティマイザ、環境の初期化 ---

# メインのモデル (学習で重みが更新される)
policy_net = OthelloDQN_ViT().to(device)
# ターゲットネットワーク (Q値の「正解」を計算するために使う)
target_net = OthelloDQN_ViT().to(device)
target_net.load_state_dict(policy_net.state_dict())
target_net.eval()  # ターゲットネットは学習しない (評価モード)

# オプティマイザ (重みを更新する方法)
optimizer = optim.Adam(policy_net.parameters(), lr=0.0001)

# メモリ (リプレイバッファ)
memory = ReplayMemory(MEMORY_SIZE)

# オセロ環境
env = OthelloEnv()

# --- 4. 補助関数 (状態の前処理、行動選択) ---

def preprocess_state(board, player):
    """
    (8, 8) のNumpy配列を、モデル入力用の (2, 8, 8) Torchテンソルに変換する
    player: 現在のプレイヤー (1 or -1)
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

# ε-greedy法による行動選択
steps_done = 0


if os.path.exists(CHECKPOINT_PATH):
    print(f"'{CHECKPOINT_PATH}' から学習を再開します。")
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
    
    policy_net.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    steps_done = checkpoint['steps_done'] # 保存したステップ数を復元
    
    print(f"ステップ数 {steps_done} から再開します。")
else:
    print("新規に学習を開始します。")


def select_action(state, valid_moves_mask):
    """
    現在の状態(state)と合法手のマスク(valid_moves_mask)に基づき、
    ε-greedy法で行動を決定する
    """
    global steps_done
    sample = random.random()
    # ε (イプシロン) の値を計算 (徐々に小さくなる)
    eps_threshold = EPS_END + (EPS_START - EPS_END) * \
        math.exp(-1. * steps_done / EPS_DECAY)
    steps_done += 1

    if sample > eps_threshold:
        # 【活用 (Exploit)】: モデルが予測する最善の手を選ぶ
        with torch.no_grad(): # 勾配計算はしない
            # 1. モデルに状態を入力し、64マス全てのQ値を取得
            # policy_net(state) は (1, 64) の形状
            q_values = policy_net(state)[0] # (64) の形状にする
            
            # 2. 合法手 (mask=True) 以外のQ値を-infinityにして、選ばれないようにする
            q_values[~valid_moves_mask] = -float('inf')
            
            # 3. Q値が最大となるインデックス (0〜63) を取得
            action_idx = q_values.argmax().item()
            
    else:
        # 【探索 (Explore)】: ランダムな手を選ぶ
        # 合法手 (True) のインデックスを取得
        valid_indices = np.where(valid_moves_mask)[0]
        action_idx = random.choice(valid_indices)

    # (r, c) 形式に変換
    r = action_idx // BOARD_SIZE
    c = action_idx % BOARD_SIZE
    
    # 0〜63のインデックスと、(r, c) のタプルを両方返す
    return torch.tensor([[action_idx]], device=device, dtype=torch.long), (r, c)

# --- 5. 学習ステップ (モデルの最適化) ---

def optimize_model():
    """
    リプレイバッファからバッチを取り出し、モデルを1ステップ学習させる
    """
    if len(memory) < BATCH_SIZE:
        return # バッチサイズ分の経験が貯まるまでは学習しない

    # 1. バッチをサンプリング
    transitions = memory.sample(BATCH_SIZE)
    # (state, action, next_state, reward, done) の組をバッチサイズ分にまとめる
    batch = Transition(*zip(*transitions))

    # 2. バッチからデータを抽出
    state_batch = torch.cat(batch.state)       # (B, 2, 8, 8)
    action_batch = torch.cat(batch.action)     # (B, 1)
    reward_batch = torch.cat(batch.reward)     # (B)
    next_state_batch = torch.cat(batch.next_state) # (B, 2, 8, 8)
    done_batch = torch.cat(batch.done)         # (B)

    # 3. Q(s, a) の計算
    # policy_netからQ値 (B, 64) を計算し、実際に行動したaction (B, 1) のQ値 (B, 1) を抜き出す
    state_action_values = policy_net(state_batch).gather(1, action_batch)

    # 4. V(s') = max_a' Q_target(s', a') の計算
    # 次の状態 (next_state) での最大のQ値をターゲットネットワークで計算
    # (注意: 次の状態が「合法手がない」場合はQ値が-infになるためマスク処理が本当は必要だが、
    #  ここでは簡略化のため、終了状態(done)でなければそのままmax Qを計算する)
    
    # next_state_batch (B, 2, 8, 8) -> target_net -> (B, 64) -> max(1) -> (B, 1)
    next_state_values = target_net(next_state_batch).max(1)[0].detach() # detach()で勾配計算から切り離す
    
    # もしゲーム終了(done=True)なら、次の状態の価値は 0 とする
    next_state_values[done_batch] = 0.0

    # 5. 期待Q値 (ターゲット) の計算
    # Y = r + γ * V(s')
    expected_state_action_values = (next_state_values * GAMMA) + reward_batch

    # 6. 損失 (Loss) の計算
    # Huber損失 (Smooth L1 Loss) を使う (MSEより外れ値に強い)
    loss = F.smooth_l1_loss(state_action_values, expected_state_action_values.unsqueeze(1))

    # 7. モデルの更新
    optimizer.zero_grad() # 勾配をリセット
    loss.backward()       # 逆伝播
    optimizer.step()      # 重みを更新
    return loss.item()

# --- 6. メイン学習ループ ---

print("学習を開始します...")
total_wins = 0
overall_total_wins = 0
recent_losses = []


for i_episode in range(NUM_EPISODES):
    # 1. 環境をリセット
    board = env.reset()
    state = preprocess_state(board, env.current_player) # プレイヤー1 (DQN) の視点
    
    p1_last_transition = None # プレイヤー1の (s, a) を一時的に保存する
    
    for t in range(100): # 1ゲームの最大ターン数 (長すぎると強制終了)
        
        # --- プレイヤー1 (DQNエージェント) のターン ---
        if env.current_player == 1:
            # 合法手を取得
            valid_moves, mask = env.get_valid_moves(player=1)
            
            if not valid_moves:
                # パス
                action = None
                action_idx_tensor = None
            else:
                # 行動を選択
                action_idx_tensor, action = select_action(state, mask)

            # (s, a) を保存しておく
            p1_last_transition = (state, action_idx_tensor)
            
            # 環境を1ステップ進める (石を置く)
            # 戻り値は (次の盤面, 報酬, 終了フラグ)
            board, reward_p1, done = env.step(action)
            
            # この時点では、まだ (s, a, r, s') が揃わない (相手の番が終わってない)

        # --- プレイヤー2 (ランダム) のターン ---
        else:
            # 相手 (ランダムエージェント) の行動
            valid_moves, _ = env.get_valid_moves(player=-1)
            
            if not valid_moves:
                action = None # パス
            else:
                action = random.choice(valid_moves) # ランダムに選択
            
            # 環境を1ステップ進める
            board, reward_p2, done = env.step(action)
            
            # 報酬をDQN (P1) 視点に変換
            # P2が勝てば P2に+1, P1に-1。 P1が勝てば P2に-1, P1に+1。
            reward_p1 = -reward_p2 
            
            # --- ここでDQNの「経験」が1セット揃う ---
            # s = P1が行動した時の盤面
            # a = P1が選んだ行動
            # r = P1が最終的に得た報酬 (途中は0, 終局時に+1 or -1)
            # s' = 相手の番が終わった後の、P1が次に見る盤面
            
            if p1_last_transition: # P1がパスしてない場合
                last_state, last_action_idx = p1_last_transition

                if last_action_idx is not None:
                    next_state = preprocess_state(board, player=1) # 次のP1のターンから見た盤面
                    
                    # 報酬と終了フラグをテンソルに変換
                    reward_tensor = torch.tensor([reward_p1], device=device, dtype=torch.float32)
                    done_tensor = torch.tensor([done], device=device, dtype=torch.bool)
                    
                    # リプレイバッファに保存
                    memory.push(last_state, last_action_idx, next_state, reward_tensor, done_tensor)

                    loss_val = optimize_model() # lossの値を受け取る
                    if loss_val is not None: # 学習が実行された場合のみ
                        recent_losses.append(loss_val) # リストに追加
            
            # 状態を更新
            state = preprocess_state(board, player=1)

        # 2. モデルの学習 (毎ターン実行)
        # (P1のターン、P2のターンの両方で学習ステップを実行する)
        # optimize_model()

        if done:
            # ゲーム終了
            if reward_p1 == 1: # P1 (DQN) が勝った
                total_wins += 1
                overall_total_wins += 1
            break # ゲームループを抜ける
            
    # --- 1エピソード (1ゲーム) 終了時の処理 ---
    
    if (i_episode + 1) % 10 == 0:
        win_rate = (total_wins / 10) * 100
        eps_threshold = EPS_END + (EPS_START - EPS_END) *  math.exp(-1. * steps_done / EPS_DECAY)
        if recent_losses: # リストが空でなければ
             avg_loss = sum(recent_losses) / len(recent_losses)
        else:
             avg_loss = 0 # まだ学習が始まっていない (lossが記録されていない)
             
        # print文に avg_loss を追加
        print(f"エピソード {i_episode+1}/{NUM_EPISODES} 完了 | 直近10回の勝率: {win_rate:.1f}% | ε: {eps_threshold:.2f} | 平均Loss: {avg_loss:.4f}")
        
        total_wins = 0 # 勝率をリセット
        recent_losses.clear()

    # ターゲットネットワークの更新
    if i_episode % TARGET_UPDATE == 0:
        target_net.load_state_dict(policy_net.state_dict())
        
# 学習が完了しました。
print("学習が完了しました。")
overall_win_rate = (overall_total_wins / NUM_EPISODES) * 100
print("-" * 50)
print(f"全 {NUM_EPISODES} エピソードの平均勝率: {overall_win_rate:.2f}%")
print(f"(合計 {overall_total_wins} 勝)")
print("-" * 50)

# モデルと学習の進捗（チェックポイント）を保存
MODEL_DIR = "model"
CHECKPOINT_PATH = os.path.join(MODEL_DIR, "othello_dqn_checkpoint5.pth")
save_data = {
    'model_state_dict': policy_net.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'steps_done': steps_done, # ε の計算に使ったステップ数を保存
}
torch.save(save_data, CHECKPOINT_PATH)
print(f"チェックポイントを '{CHECKPOINT_PATH}' に保存しました。")