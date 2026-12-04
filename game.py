
import numpy as np
import tensorflow as tf
import os

# --------------------------------
# 1. Load trained neural network
# --------------------------------

MODEL_PATH = "tic_tac_toe_model.keras"

if not os.path.exists(MODEL_PATH):
    print("Error: Trained model not found!")
    print("Please run train_model.py first.")
    exit()

model = tf.keras.models.load_model(MODEL_PATH)

print("Neural network loaded successfully!")


# --------------------------------
# 2. Create game board
# --------------------------------

board = [" " for _ in range(9)]


# --------------------------------
# 3. Display game board
# --------------------------------

def show_board():

    print()

    for i in range(0, 9, 3):

        row = [
            board[j] if board[j] != " " else str(j + 1)
            for j in range(i, i + 3)
        ]

        print(" | ".join(row))

        if i < 6:
            print("--+---+--")

    print()


# --------------------------------
# 4. Check winner
# --------------------------------

def check_winner():

    winning_positions = [
        (0, 1, 2), (3, 4, 5), (6, 7, 8),
        (0, 3, 6), (1, 4, 7), (2, 5, 8),
        (0, 4, 8), (2, 4, 6)
    ]

    for a, b, c in winning_positions:

        if board[a] == board[b] == board[c] != " ":
            return board[a]

    if " " not in board:
        return "Draw"

    return None


# --------------------------------
# 5. Human player move
# --------------------------------

def player_move():

    while True:

        try:

            move = int(input("Choose a cell (1-9): ")) - 1

            if 0 <= move < 9 and board[move] == " ":

                board[move] = "X"
                break

            print("Invalid move! Try again.")

        except ValueError:

            print("Please enter a valid number.")


# --------------------------------
# 6. Convert board to neural input
# --------------------------------

def prepare_input():

    state = []

    for cell in board:

        if cell == "X":
            state.append(-1)

        elif cell == "O":
            state.append(1)

        else:
            state.append(0)

    return np.array(
        state,
        dtype=np.float32
    ).reshape(1, 9)


# --------------------------------
# 7. Neural network computer move
# --------------------------------

def computer_move():

    print("\nNeural network is thinking...")

    # Convert current board to model input
    state = prepare_input()

    # Get neural network predictions
    predictions = model.predict(state, verbose=0)[0]

    # Remove occupied cells from available choices
    for i in range(9):

        if board[i] != " ":
            predictions[i] = -1

    # Select the best available move
    move = int(np.argmax(predictions))

    confidence = predictions[move] * 100

    # Make the move
    board[move] = "O"

    print("Neural network chose cell:", move + 1)
    print(f"Prediction score: {confidence:.2f}%")


# --------------------------------
# 8. Main game
# --------------------------------

def play_game():

    print("\nWelcome to Neural Tic-Tac-Toe!")
    print("You are X")
    print("Computer is O")
    print("Computer uses a trained neural network.")

    while True:

        show_board()

        # Human turn
        player_move()

        result = check_winner()

        if result:
            break

        # Neural network turn
        computer_move()

        result = check_winner()

        if result:
            break

    # Final board
    show_board()

    if result == "Draw":

        print("Game ended in a draw!")

    elif result == "X":

        print("You win!")

    else:

        print("Neural network wins!")


# --------------------------------
# 9. Start game
# --------------------------------

if __name__ == "__main__":
    play_game()
