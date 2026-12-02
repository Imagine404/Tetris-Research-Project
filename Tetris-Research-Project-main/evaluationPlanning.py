from heapq import nlargest
import numpy as np
from features import board_features
from graphs.graphs import ExplicitGraphNode as graphNode
from placementAStar import planPlacementInputs, getMoves, isMovePossible
from tetris_sim import OFFSETS, fits, get_placements, COLS, ROWS, PieceSequence
import time
from sim_play import render


# order : aggregate height, holes, bumpiness, max height.
WEIGHTS = np.array([-0.51, -0.36, -0.18, 0.0])
LINES_WEIGHT = 0.76
LINE_CLEAR_RATIOS = (0, 1, 2.5, 7.5, 30) # the score gets multiplied depending on how many lines cleared at once

# The order here matches the hardcoded rotations in the button planner.
ROTATION_NAMES = {
    "T": ["Tu", "Tr", "Td", "Tl"],
    "J": ["Ju", "Jr", "Jd", "Jl"],
    "Z": ["Zh", "Zv"],
    "O": ["O"],
    "S": ["Sh", "Sv"],
    "L": ["Lu", "Lr", "Ld", "Ll"],
    "I": ["Iv", "Ih"],
}

# Uses the given features & weights 
def scoreBoard(board, totalLines, weights, linesWeight):
    features = board_features(board)
    boardScore = 0.0
    for weight, feature in zip(weights, features):
        boardScore += weight * feature
    return float(boardScore + linesWeight * totalLines)


# get_placements gives us the column & orientation but leaves out the row.
# Drop the piece on the original board to find where its pivot lands.
def getTargetPose(board, piece, orient, x):
    targetX = x
    targetY = 0
    cells = OFFSETS[orient]
    while fits(board, cells, targetX, targetY + 1):
        targetY += 1

    targetRotation = ROTATION_NAMES[piece].index(orient)
    return (targetX, targetY, targetRotation)


# discovery function used to find neighbor nodes
def discover(node, piece, weights, linesWeight):
    children = []
    # Try each place the current piece can land on this node's board.
    for orient, x, board, lines in get_placements(node.board, piece):
        child = graphNode(f"{node.key}/{orient},{x}", neighbors=[])
        child.board = board
        child.totalLines = node.totalLines + lines
        # Keep the move we can actually play, even when looking several pieces ahead.
        child.firstPlacement = node.firstPlacement
        if child.firstPlacement is None:
            child.firstPlacement = (orient, x)

        child.score = scoreBoard(board, child.totalLines, weights, linesWeight)
        # A piece lock is one-way. Add the edge without creating a reverse link.
        node.addNewNeighbor([child, 1])
        children.append(child)

    return children


def planPlacement(board, currentPiece, nextPieces=(), weights=WEIGHTS, linesWeight=LINES_WEIGHT, beamWidth=20):
    # Pass only pieces the bot can see. With no preview this just scores the current piece.
    pieces = [currentPiece, *nextPieces]

    start = graphNode("start", neighbors=[])
    start.board = board
    start.totalLines = 0
    start.firstPlacement = None
    frontier = [start]
    # Each layer of the search places one more piece.
    for piece in pieces:
        candidates = []

        # Explore the next placements from every board we kept last time.
        for node in frontier:
            children = discover(node, piece, weights, linesWeight)
            candidates.extend(children)

        # Keep the best boards to explore for the next piece.
        bestNodes = nlargest(beamWidth, candidates, key=lambda node: node.score) # <= gets the top n nodes from the heap
        if not bestNodes:
            break

        frontier = bestNodes

    # If every branch tops out, use the best branch from the deepest layer we reached.
    firstPlacement = frontier[0].firstPlacement
    if firstPlacement is None:
        return None

    orient, x = firstPlacement
    return getTargetPose(board, currentPiece, orient, x)


# Pick where to place the current piece & get the buttons to move it there.
def planButtons(board, currentPiece, startPose, nextPieces=()):
    targetPose = planPlacement(board, currentPiece, nextPieces)
    if targetPose is None:
        return None

    return planPlacementInputs(board, currentPiece, startPose, targetPose)

def playAStarGame(seed=0, maxPieces=500, watch=True):

    board = np.zeros((ROWS, COLS), dtype=int)
    seq = PieceSequence(seed)
    startPose = (4, 0, 0)
    pieces, totalLines = 0, 0

    while pieces < maxPieces:
        piece = seq.current
        rotations = [OFFSETS[orient] for orient in ROTATION_NAMES[piece]]
        if not isMovePossible(board, rotations, startPose):
            break

        targetPose = planPlacement(board, piece, nextPieces=(seq.next,))
        if targetPose is None:
            break

        candidates = []
        for orient, x, nextBoard, lines in get_placements(board, piece):
            pose = getTargetPose(board, piece, orient, x)
            score = scoreBoard(nextBoard, lines, WEIGHTS, LINES_WEIGHT)
            candidates.append((pose, nextBoard, lines, score))

        # Try the lookahead choice first, then go by board score.
        candidates.sort(key=lambda candidate: (candidate[0] == targetPose, candidate[3]),reverse=True,)

        for target, nextBoard, lines, score in candidates:
            buttons = planPlacementInputs(board, piece, startPose, target)
            if buttons is None:
                continue
            pose = startPose
            # Plays out the button presses:
            for button in buttons:
                pose = dict(getMoves(pose, len(rotations)))[button]

            board = nextBoard
            pieces += 1
            totalLines += lines
            seq.advance()
            break
        else:
            break

        if watch:
            print("\033[H\033[J", end="")
            render(board)
            print(f"pieces: {pieces} lines: {totalLines} next: {seq.current}")
            time.sleep(0.05)

    return pieces, totalLines

# Example call if the current T is at column 4, row 0, rotation 0
# & the preview shows an I piece.
#
# startX = 4
# startY = 0
# startRotation = 0
# startPose = (startX, startY, startRotation)
# buttons = planButtons(board, "T", startPose, nextPieces=("I",))



if __name__ == "__main__":
    pieces, lines = playAStarGame()
    print(f"Placed {pieces} pieces and cleared {lines} lines.")