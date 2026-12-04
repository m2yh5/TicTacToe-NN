
import tkinter as tk
from tkinter import messagebox
from pathlib import Path
import random
import numpy as np


# =========================================
# 1. Configuration
# =========================================

MODEL_PATH = Path(__file__).resolve().parent / "tic_tac_toe_model.keras"

BG = "#111827"
CELL_BG = "#1F2937"
BLUE = "#2563EB"
GREEN = "#15803D"
WHITE = "#F9FAFB"


# =========================================
# 2. Main Game Class
# =========================================

class TicTacToeGUI:

    def __init__(self, root):

        self.root = root
        self.root.title("Neural Tic-Tac-Toe")
        self.root.geometry("480x790")
        self.root.resizable(False, False)
        self.root.configure(bg=BG)

        self.board = [0] * 9

        self.buttons = []

        self.human_turn = True
        self.finished = False

        self.game_mode = "random"
        self.model = None

        self.computer_after_id = None

        self.create_interface()
        self.update_mode_buttons()
        self.refresh_board()

    # =====================================
    # 3. Graphical Interface
    # =====================================

    def create_interface(self):

        # Title
        tk.Label(
            self.root,
            text="TIC-TAC-TOE AI",
            font=("Segoe UI", 23, "bold"),
            bg=BG,
            fg=WHITE
        ).pack(pady=(18, 3))

        tk.Label(
            self.root,
            text="Choose your game mode",
            font=("Segoe UI", 11),
            bg=BG,
            fg="#9CA3AF"
        ).pack(pady=(0, 12))

        # Mode selection
        mode_frame = tk.Frame(
            self.root,
            bg=BG
        )

        mode_frame.pack(pady=5)

        self.random_button = tk.Button(
            mode_frame,
            text="SIMPLE MODE\nRandom Computer",
            font=("Segoe UI", 10, "bold"),
            width=17,
            height=2,
            bg="#263449",
            fg=WHITE,
            relief="flat",
            cursor="hand2",
            command=lambda: self.select_mode("random")
        )

        self.random_button.grid(
            row=0,
            column=0,
            padx=5
        )

        self.ai_button = tk.Button(
            mode_frame,
            text="AI MODE\nNeural Network",
            font=("Segoe UI", 10, "bold"),
            width=17,
            height=2,
            bg="#263449",
            fg=WHITE,
            relief="flat",
            cursor="hand2",
            command=lambda: self.select_mode("ai")
        )

        self.ai_button.grid(
            row=0,
            column=1,
            padx=5
        )

        # Current mode
        self.mode_label = tk.Label(
            self.root,
            text="",
            font=("Segoe UI", 10, "bold"),
            bg=BG,
            fg="#60A5FA"
        )

        self.mode_label.pack(pady=9)

        # Status
        self.status_var = tk.StringVar(
            value="Your turn! Choose a cell."
        )

        tk.Label(
            self.root,
            textvariable=self.status_var,
            font=("Segoe UI", 11, "bold"),
            bg=BG,
            fg=WHITE
        ).pack(pady=8)

        # Board
        board_frame = tk.Frame(
            self.root,
            bg=BG
        )

        board_frame.pack(pady=10)

        for i in range(9):

            button = tk.Button(
                board_frame,
                text=str(i + 1),
                font=("Segoe UI", 25, "bold"),
                width=5,
                height=1,
                bg=CELL_BG,
                fg="#9CA3AF",
                activebackground="#374151",
                activeforeground=WHITE,
                disabledforeground=WHITE,
                relief="flat",
                cursor="hand2",
                command=lambda index=i: self.human_move(index)
            )

            button.grid(
                row=i // 3,
                column=i % 3,
                padx=5,
                pady=5
            )

            self.buttons.append(button)

        # =================================
        # Restart button - Always visible
        # =================================

        self.restart_button = tk.Button(
            self.root,
            text="RESTART GAME",
            font=("Segoe UI", 12, "bold"),
            width=22,
            bg=BLUE,
            fg=WHITE,
            activebackground="#1D4ED8",
            activeforeground=WHITE,
            relief="flat",
            cursor="hand2",
            padx=10,
            pady=10,
            command=self.restart_game
        )

        self.restart_button.pack(pady=(12, 8))

        # Footer
        tk.Label(
            self.root,
            text="Powered by Python and TensorFlow",
            font=("Segoe UI", 9),
            bg=BG,
            fg="#6B7280"
        ).pack(pady=5)

    # =====================================
    # 4. Load Neural Network
    # =====================================

    def load_ai_model(self):

        if self.model is not None:
            return True

        if not MODEL_PATH.exists():

            messagebox.showerror(
                "Model Not Found",
                "tic_tac_toe_model.keras was not found!"
            )

            return False

        try:

            import tensorflow as tf

            self.status_var.set(
                "Loading neural network..."
            )

            self.root.update_idletasks()

            self.model = tf.keras.models.load_model(
                MODEL_PATH
            )

            return True

        except Exception as error:

            messagebox.showerror(
                "Model Error",
                str(error)
            )

            return False

    # =====================================
    # 5. Select Mode
    # =====================================

    def select_mode(self, mode):

        if self.game_mode == mode:
            return

        if mode == "ai":

            if not self.load_ai_model():
                return

        self.game_mode = mode

        self.update_mode_buttons()

        self.restart_game()

    # =====================================
    # 6. Update Mode Buttons
    # =====================================

    def update_mode_buttons(self):

        if self.game_mode == "random":

            self.random_button.configure(
                bg=BLUE
            )

            self.ai_button.configure(
                bg="#263449"
            )

            self.mode_label.configure(
                text="Current Mode: SIMPLE - Random",
                fg="#60A5FA"
            )

        else:

            self.random_button.configure(
                bg="#263449"
            )

            self.ai_button.configure(
                bg=GREEN
            )

            self.mode_label.configure(
                text="Current Mode: AI - Neural Network",
                fg="#4ADE80"
            )

    # =====================================
    # 7. Refresh Board
    # =====================================

    def refresh_board(self):

        for i, button in enumerate(self.buttons):

            cell = self.board[i]

            if cell == -1:

                text = "X"
                color = "#60A5FA"
                state = tk.DISABLED

            elif cell == 1:

                text = "O"
                color = "#F59E0B"
                state = tk.DISABLED

            else:

                text = str(i + 1)
                color = "#9CA3AF"

                state = (
                    tk.NORMAL
                    if self.human_turn and not self.finished
                    else tk.DISABLED
                )

            button.configure(
                text=text,
                fg=color,
                state=state
            )

    # =====================================
    # 8. Check Winner
    # =====================================

    def check_result(self):

        winning_positions = [
            (0, 1, 2),
            (3, 4, 5),
            (6, 7, 8),
            (0, 3, 6),
            (1, 4, 7),
            (2, 5, 8),
            (0, 4, 8),
            (2, 4, 6)
        ]

        for a, b, c in winning_positions:

            if (
                self.board[a] ==
                self.board[b] ==
                self.board[c] != 0
            ):

                return self.board[a]

        if 0 not in self.board:
            return 0

        return None

    # =====================================
    # 9. Finish Game
    # =====================================

    def finish_game(self, result):

        self.finished = True
        self.human_turn = False

        self.refresh_board()

        if result == -1:

            self.status_var.set(
                "Congratulations! You Won!"
            )

        elif result == 1:

            if self.game_mode == "ai":

                self.status_var.set(
                    "Neural Network Wins!"
                )

            else:

                self.status_var.set(
                    "Random Computer Wins!"
                )

        else:

            self.status_var.set(
                "Game ended in a Draw!"
            )

    # =====================================
    # 10. Human Move
    # =====================================

    def human_move(self, index):

        if self.finished or not self.human_turn:
            return

        if self.board[index] != 0:
            return

        self.board[index] = -1

        self.human_turn = False

        self.refresh_board()

        result = self.check_result()

        if result is not None:

            self.finish_game(result)
            return

        if self.game_mode == "ai":

            self.status_var.set(
                "Neural Network is thinking..."
            )

        else:

            self.status_var.set(
                "Random Computer is choosing..."
            )

        self.computer_after_id = self.root.after(
            400,
            self.computer_move
        )

    # =====================================
    # 11. Computer Move
    # =====================================

    def computer_move(self):

        self.computer_after_id = None

        if self.finished:
            return

        available_moves = [
            i for i in range(9)
            if self.board[i] == 0
        ]

        if not available_moves:
            return

        if self.game_mode == "random":

            move = random.choice(
                available_moves
            )

        else:

            state = np.array(
                self.board,
                dtype=np.float32
            ).reshape(1, 9)

            predictions = self.model.predict(
                state,
                verbose=0
            )[0].copy()

            for i in range(9):

                if self.board[i] != 0:
                    predictions[i] = -np.inf

            move = int(np.argmax(predictions))

        self.board[move] = 1

        self.refresh_board()

        result = self.check_result()

        if result is not None:

            self.finish_game(result)

        else:

            self.human_turn = True

            if self.game_mode == "ai":

                self.status_var.set(
                    f"Neural Network chose cell {move + 1}. Your turn!"
                )

            else:

                self.status_var.set(
                    f"Random Computer chose cell {move + 1}. Your turn!"
                )

            self.refresh_board()

    # =====================================
    # 12. Restart Game
    # =====================================

    def restart_game(self):

        if self.computer_after_id is not None:

            self.root.after_cancel(
                self.computer_after_id
            )

            self.computer_after_id = None

        self.board = [0] * 9

        self.human_turn = True
        self.finished = False

        if self.game_mode == "ai":

            self.status_var.set(
                "New AI Game! Your turn."
            )

        else:

            self.status_var.set(
                "New Simple Game! Your turn."
            )

        self.refresh_board()


# =========================================
# 13. Run Application
# =========================================

if __name__ == "__main__":

    root = tk.Tk()

    app = TicTacToeGUI(root)

    root.mainloop()
