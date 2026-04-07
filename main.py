from solution import train
from solution import predict


def test_train():
    train.main()


def test_predict(x = 1200, y= 700, source='top'):
    x_door2, y_door2 = predict.predict(x, y, source)
    print("results predict")
    print(f"Input:  {source} camera ({x:.1f}, {y:.1f})")
    print(f"Output: door2 camera ({x_door2:.1f}, {y_door2:.1f})")
    
    
if __name__ == '__main__':
    test_train()
    test_predict()
    