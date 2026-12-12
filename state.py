from math import sqrt

class State:
    """
    2D state.
    """

    def __init__(self, x, y, parent, cost=float("inf")):
        self.x = x
        self.y = y
        self.parent = parent
        self.children = []
        self.cost = cost


    def __eq__(self, state):
        """
        When are two states equal?
        """
        return state and self.x == state.x and self.y == state.y

    def __hash__(self):
        """
        The hash function for this object. This is necessary to have when we
        want to use State objects as keys in dictionaries
        """
        return hash((self.x, self.y))

    def euclidean_distance(self, state):
        assert (state)
        return sqrt((state.x - self.x)**2 + (state.y - self.y)**2)

    def update_cost(self):
            """
            Updates the cost of this state and all its descendants.
            """
            if self.parent is not None:
                self.cost = self.parent.cost + self.euclidean_distance(self.parent)
    
            for child in self.children:
                child.update_cost()
    
    def reparent(self, new_parent):
        """
        Changes the parent of this state and updates the costs of its descendants.
        """

        # self.cost == 0 is to check if this is the root state or a unconnected state
        if self.parent is None and self.cost == 0: 
            raise ValueError("Cannot reparent the root")

        if new_parent is None:
            raise ValueError("New parent cannot be None")

        # Check if reparenting would create a cycle. If it would, raise an exception.
        curr = new_parent
        while curr is not None:
            if curr is self:
                raise ValueError("Reparenting would create a cycle")
            curr = curr.parent

        # Remove this state from its old parent's children
        if self.parent is not None and self in self.parent.children:
            self.parent.children.remove(self)

        self.parent = new_parent
        new_parent.children.append(self)
        self.update_cost()