from graphs.graphs import ImplicitGraphNode as graphNode
from graphs.searchAlgs import AStarImplicit


# Gives all the potential moves and returns their resulting poses
def getMoves(pose, numRotations):
    x, y, orient = pose
    return [
        ("left", (x - 1, y, orient)),
        ("right", (x + 1, y, orient)),
        ("down", (x, y + 1, orient)),
        ("A", (x, y, (orient + 1) % numRotations)), # num rotations depends on the piece (2 or 4)
        ("B", (x, y, (orient - 1) % numRotations)),
    ]

# Gets the horizontal distence from the piece to the target. Only gets horzantal
# Used as a hueristic function to nudge the piece to be placed in the correct row
def distance(pose, target, numRotations):
    x, y, orient = pose
    targetX, targetY, targetOrient = target
    turns = abs(orient - targetOrient)
    turns = min(turns, numRotations - turns)
    return abs(x - targetX) + turns

# Checks to see if a button press would cause the piece to be out of the board - is the move legal?
def isMovePossible (board, rotations, pose):
    x, y, orient = pose
    rows, cols = board.shape
    for dx, dy in rotations[orient]:
        col = x + dx
        row = y + dy
        if col < 0 or col >= cols or row >= rows:
            return False
        # A piece can stick out above the board at spawn.
        if row >= 0 and board[row, col] != 0:
            return False
    return True

def getBoardPieceRotations(piece):
    pieceRotations = {
        "T": [
            [(0, -1), (-1, 0), (0, 0), (1, 0)],  # Tu
            [(0, -1), (0, 0), (1, 0), (0, 1)],   # Tr
            [(-1, 0), (0, 0), (1, 0), (0, 1)],   # Td
            [(0, -1), (-1, 0), (0, 0), (0, 1)],  # Tl
        ],
        "J": [
            [(-1, -1), (-1, 0), (0, 0), (1, 0)],  # Ju
            [(0, -1), (1, -1), (0, 0), (0, 1)],   # Jr
            [(-1, 0), (0, 0), (1, 0), (1, 1)],    # Jd
            [(0, -1), (0, 0), (-1, 1), (0, 1)],   # Jl
        ],
        "Z": [
            [(-1, 0), (0, 0), (0, 1), (1, 1)],   # Zh
            [(1, -1), (0, 0), (1, 0), (0, 1)],   # Zv
        ],
        "O": [
            [(-1, 0), (0, 0), (-1, 1), (0, 1)],
        ],
        "S": [
            [(0, 0), (1, 0), (-1, 1), (0, 1)],   # Sh
            [(0, -1), (0, 0), (1, 0), (1, 1)],   # Sv
        ],
        "L": [
            [(1, -1), (-1, 0), (0, 0), (1, 0)],   # Lu
            [(0, -1), (0, 0), (0, 1), (1, 1)],    # Lr
            [(-1, 0), (0, 0), (1, 0), (-1, 1)],   # Ld
            [(-1, -1), (0, -1), (0, 0), (0, 1)],  # Ll
        ],
        "I": [
            [(0, -2), (0, -1), (0, 0), (0, 1)],   # Iv
            [(-2, 0), (-1, 0), (0, 0), (1, 0)],   # Ih
        ],
    }
    return pieceRotations[piece]

"""
Main function to acutally get the button inputs to cause the peice to get where it needs to go:
board = bitMap of the board 
pieceType = Type of peice, eg. "T"
start = starting loaction and orentation of starting piece in form of : (pieceX, pieceY, piece)
target = starting loaction and orentation of ending piece in form of : (pieceX, pieceY, piece)

buttons = planPlacementInputs(board, rotations, start, target)
"""
def planPlacementInputs(board, pieceType, start, target):
    targetX, targetY, targetOrient = target
    if start == target:
        return []

    rotations = getBoardPieceRotations(pieceType)

    numRotations = len(rotations)

    # Discovery function for A* - Returns 
    def discover(node, neighbors):
        pose = node.stateValue
        # A and B can lead to the same pose on a two-rotation piece.
        seen = {pose}
        for neighbor, cost in neighbors:
            seen.add(neighbor.stateValue)

        newNeighbors = []
        for button, nextPose in getMoves(pose, numRotations):
            # There is no up move in this grid model.
            if nextPose in seen or nextPose[1] > targetY: # If the move causes it to be below the target ignore move
                continue
            if isMovePossible(board, rotations, nextPose):
                child = graphNode(str(nextPose), nextPose, discover, neighbors=[])
                child.button = button
                newNeighbors.append([child, 1])
                seen.add(nextPose)
        return newNeighbors

    def isEnd(node):
        return node.stateValue == target

    def heuristic(node):
        return distance(node.stateValue, target, numRotations)

    startNode = graphNode(str(start), start, discover, neighbors=[])
    result = AStarImplicit(startNode, isEnd, heuristic)
    if result is None:
        return None 
     
    depth, nodeCost, path, nodesSearched, success = result
    if success:
        return [node.button for node in path[1:]]
    return None
