"""デモ

ルール:
1. Chanceが秘密のビット 0/1 を選ぶ。
2. Player 0は秘密を知ったうえで、公開シグナル 0/1 を出す。
3. Player 1は公開シグナルだけを見て、秘密を推測する。
4. 推測が正しければPlayer 1の勝ち。外れればPlayer 0の勝ち。
"""

from __future__ import annotations

import enum
from typing import Optional

import numpy as np
import pyspiel


class Action(enum.IntEnum):
    ZERO = 0
    ONE = 1


_NUM_PLAYERS = 2


_GAME_TYPE = pyspiel.GameType(
    short_name="python_hidden_bit",
    long_name="Python Hidden Bit Signaling Game",
    dynamics=pyspiel.GameType.Dynamics.SEQUENTIAL,
    chance_mode=pyspiel.GameType.ChanceMode.EXPLICIT_STOCHASTIC,
    information=pyspiel.GameType.Information.IMPERFECT_INFORMATION,
    utility=pyspiel.GameType.Utility.ZERO_SUM,
    reward_model=pyspiel.GameType.RewardModel.TERMINAL,
    max_num_players=_NUM_PLAYERS,
    min_num_players=_NUM_PLAYERS,
    provides_information_state_string=True,
    provides_information_state_tensor=True,
    provides_observation_string=True,
    provides_observation_tensor=True,
    provides_factored_observation_string=True,
)


_GAME_INFO = pyspiel.GameInfo(
    # Player 0とPlayer 1の行動はいずれも0か1
    num_distinct_actions=2,

    # Chanceの結果も0か1
    max_chance_outcomes=2,

    num_players=_NUM_PLAYERS,
    min_utility=-1.0,
    max_utility=1.0,
    utility_sum=0.0,

    # Chanceを除くと、signalとguessの2手
    max_game_length=2,
)


class HiddenBitGame(pyspiel.Game):
    """ゲームルール全体を表すクラス。"""

    def __init__(self, params=None):
        super().__init__(
            _GAME_TYPE,
            _GAME_INFO,
            params or {},
        )

    def new_initial_state(self):
        return HiddenBitState(self)

    def make_py_observer(self, iig_obs_type=None, params=None):
        return HiddenBitObserver(
            iig_obs_type
            or pyspiel.IIGObservationType(perfect_recall=False),
            params,
        )


class HiddenBitState(pyspiel.State):
    """1回のプレイにおける状態。"""

    def __init__(self, game: HiddenBitGame):
        super().__init__(game)

        # Player 0だけが知る秘密
        self.secret: Optional[int] = None

        # Player 0が出す公開シグナル
        self.signal: Optional[int] = None

        # Player 1による秘密の推測
        self.guess: Optional[int] = None

    def current_player(self):
        """現在行動するプレイヤーを返す。"""

        if self.is_terminal():
            return pyspiel.PlayerId.TERMINAL

        if self.secret is None:
            return pyspiel.PlayerId.CHANCE

        if self.signal is None:
            return 0

        return 1

    def _legal_actions(self, player):
        """各プレイヤーが選べる行動。"""

        if player not in (0, 1):
            return []

        return [Action.ZERO, Action.ONE]

    def chance_outcomes(self):
        """Chanceが秘密を選ぶ確率分布。"""

        if not self.is_chance_node():
            raise RuntimeError("現在の状態はChanceノードではありません")

        return [
            (Action.ZERO, 0.5),
            (Action.ONE, 0.5),
        ]

    def _apply_action(self, action):
        """状態に行動を適用する。"""

        action = int(action)

        if action not in (Action.ZERO, Action.ONE):
            raise ValueError(f"不正な行動です: {action}")

        if self.secret is None:
            self.secret = action
            return

        if self.signal is None:
            self.signal = action
            return

        if self.guess is None:
            self.guess = action
            return

        raise RuntimeError("終端状態には行動を適用できません")

    def _action_to_string(self, player, action):
        action = int(action)

        if player == pyspiel.PlayerId.CHANCE:
            return f"ChooseSecret({action})"

        if player == 0:
            return f"Signal({action})"

        if player == 1:
            return f"Guess({action})"

        return str(action)

    def is_terminal(self):
        return self.guess is not None

    def returns(self):
        """各プレイヤーの利得を返す。"""

        if not self.is_terminal():
            return [0.0, 0.0]

        player1_correct = self.guess == self.secret

        if player1_correct:
            return [-1.0, 1.0]

        return [1.0, -1.0]

    def __str__(self):
        """デバッグ用の完全な内部状態。

        ここではsecretも表示するため、プレイヤーに渡す観測には使わない。
        """

        secret = "-" if self.secret is None else self.secret
        signal = "-" if self.signal is None else self.signal
        guess = "-" if self.guess is None else self.guess

        return (
            f"secret={secret} "
            f"signal={signal} "
            f"guess={guess}"
        )


class HiddenBitObserver:
    """プレイヤーごとの観測と情報状態を作る。"""

    def __init__(self, iig_obs_type, params):
        if params:
            raise ValueError(
                f"Observerパラメータは未対応です: {params}"
            )

        pieces = [
            # 観測対象のプレイヤー
            ("player", 2, (2,)),
        ]

        if (
            iig_obs_type.private_info
            == pyspiel.PrivateInfoType.SINGLE_PLAYER
        ):
            # Player 0だけに秘密を設定する。
            # Player 1ではすべて0になる。
            pieces.append(("secret", 2, (2,)))

        if iig_obs_type.public_info:
            # インデックス:
            # 0 = シグナル未選択
            # 1 = シグナル0
            # 2 = シグナル1
            pieces.append(("signal", 3, (3,)))

        total_size = sum(size for _, size, _ in pieces)

        self.tensor = np.zeros(total_size, dtype=np.float32)
        self.dict = {}

        offset = 0

        for name, size, shape in pieces:
            self.dict[name] = self.tensor[
                offset : offset + size
            ].reshape(shape)

            offset += size

    def set_from(self, state: HiddenBitState, player: int):
        """指定プレイヤーの視点でTensorを更新する。"""

        if player not in (0, 1):
            raise ValueError(f"不正なプレイヤーです: {player}")

        self.tensor.fill(0)

        self.dict["player"][player] = 1

        # 秘密を知るのはPlayer 0だけ
        if (
            "secret" in self.dict
            and player == 0
            and state.secret is not None
        ):
            self.dict["secret"][state.secret] = 1

        if "signal" in self.dict:
            if state.signal is None:
                self.dict["signal"][0] = 1
            else:
                self.dict["signal"][state.signal + 1] = 1

    def string_from(self, state: HiddenBitState, player: int):
        """指定プレイヤーの視点を文字列で返す。"""

        pieces = [f"p{player}"]

        # Player 0だけがsecretを観測できる
        if "secret" in self.dict and player == 0:
            secret = "-" if state.secret is None else state.secret
            pieces.append(f"secret={secret}")

        # signalは公開情報
        if "signal" in self.dict:
            signal = "-" if state.signal is None else state.signal
            pieces.append(f"signal={signal}")

        return " ".join(pieces)


# このモジュールをimportした時点でゲーム名を登録する。
pyspiel.register_game(_GAME_TYPE, HiddenBitGame)


def demo():
    game = pyspiel.load_game("python_hidden_bit")
    state = game.new_initial_state()

    print("初期状態:", state)
    print("current_player:", state.current_player())

    # Chanceが秘密1を選ぶ
    state.apply_action(Action.ONE)

    print("\n秘密決定後")
    print("内部状態:", state)
    print("Player 0:", state.information_state_string(0))
    print("Player 1:", state.information_state_string(1))

    # Player 0が、秘密とは異なるシグナル0を出す
    state.apply_action(Action.ZERO)

    print("\nシグナル送信後")
    print("内部状態:", state)
    print("Player 0:", state.information_state_string(0))
    print("Player 1:", state.information_state_string(1))

    # Player 1が秘密1だと推測
    state.apply_action(Action.ONE)

    print("\n終局")
    print("内部状態:", state)
    print("returns:", state.returns())


if __name__ == "__main__":
    demo()