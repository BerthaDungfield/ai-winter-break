def main() -> None:

    import numpy as np
    a = np.array ([[1,2,3],[4,5,6]])
    print(a.shape)

    # testing indexing and slicing
    b = np.array([[1,2,3,4],
                 [5,6,7,8],
                 [9,10,11,12]])
    print(b[b<5]) # prints numbers less than 5

    # testing conditionals
    five_up = (b > 5) | (b == 5)
    print(five_up)

    # Woah ok nonzero to find incides of elements that are something

    b = np.nonzero(b<5)
    print(b) # returns a tuple of arrays, one for each dimension.

    # splitting arrays horizontally using hsplit

    x = np.arange(1,25).reshape(2,12)
    # splitting the array into three equally shaped arrays
    print(np.hsplit(x,3))

    # Ok now we're starting finally on basic array operations
    data = np.array([1,2])
    ones = np.ones(2, dtype=np.int_)
    # Adding arrays together via plus sign
    print(data + ones)

    # Challenge: given `x = np.array([1, 2, 3, 4])` and `y = 2 * x + 1`, compute the mean squared error of the guess `y_hat = 1.5 * x + 1` in one line, with no for loop. (This is the cost function from Ng's lectures.)
    
    # So This is what claude wants me to do, I'll try not to use ai for this
    
    #So we have
    x = np.array([1,2,3,4])
    #and
    y = 2 * x + 1
    #and we want to find the mean squared error of the guess
    
    y_hat = 1.5 * x + 1 

    # to get the mean squared error, y_hat - y ^2 and then take me mean
    # 

    print(((y_hat - y) ** 2).mean(), "is the mean")