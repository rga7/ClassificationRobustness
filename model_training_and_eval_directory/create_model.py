import gin
import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1, activation_fn=nn.ReLU):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(
            in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(
            planes, planes, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_planes,
                    self.expansion * planes,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(self.expansion * planes),
            )
        self.relu1 = activation_fn()
        self.relu2 = activation_fn()

    def forward(self, x):
        out = self.relu1(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = self.relu2(out)
        return out


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_planes, planes, stride=1, activation_fn=nn.ReLU):
        super(Bottleneck, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(
            planes, planes, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(
            planes, self.expansion * planes, kernel_size=1, bias=False
        )
        self.bn3 = nn.BatchNorm2d(self.expansion * planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_planes,
                    self.expansion * planes,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(self.expansion * planes),
            )
        self.relu = activation_fn()

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        out += self.shortcut(x)
        out = self.relu(out)
        return out


class ResNet(nn.Module):
    def __init__(
        self,
        mean,
        std,
        num_classes=10,
        depth=18,
        width=0,  # Used to make the constructor consistent
        activation_fn=nn.ReLU,
        num_input_channels=3,
        adaptive_pooling=False,
    ):
        super(ResNet, self).__init__()
        self.mean = torch.tensor(mean).view(1, num_input_channels, 1, 1)
        self.std = torch.tensor(std).view(1, num_input_channels, 1, 1)
        self.mean_cuda = None
        self.std_cuda = None

        if depth == 18:
            block = BasicBlock
            num_blocks = (2, 2, 2, 2)
        elif depth == 34:
            block = BasicBlock
            num_blocks = (3, 4, 6, 3)
        else:
            raise ValueError("Unsupported `depth`")

        self.in_planes = 64

        self.conv1 = nn.Conv2d(num_input_channels, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = self._make_layer(
            block, 64, num_blocks[0], stride=1, activation_fn=activation_fn
        )
        self.layer2 = self._make_layer(
            block, 128, num_blocks[1], stride=2, activation_fn=activation_fn
        )
        self.layer3 = self._make_layer(
            block, 256, num_blocks[2], stride=2, activation_fn=activation_fn
        )
        self.layer4 = self._make_layer(
            block, 512, num_blocks[3], stride=2, activation_fn=activation_fn
        )
        self.linear = nn.Linear(512 * block.expansion, num_classes)
        self.relu = activation_fn()
        if adaptive_pooling:
            self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        else:
            self.avgpool = nn.AvgPool2d(4)

    def _make_layer(self, block, planes, num_blocks, stride, activation_fn):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride, activation_fn))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        if x.is_cuda:
            if self.mean_cuda is None:
                self.mean_cuda = self.mean.cuda()
                self.std_cuda = self.std.cuda()
            out = (x - self.mean_cuda) / self.std_cuda
        else:
            out = (x - self.mean) / self.std

        out = self.relu(self.bn1(self.conv1(out)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.avgpool(out)
        out = out.view(out.size(0), -1)
        out = self.linear(out)
        return out


class SimpleCNN_x(nn.Module):
    def __init__(self, num_classes=10, num_input_channels=1):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(num_input_channels, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(128 * 4 * 4, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        print(f"Input shape: {x.shape}")
        x = self.pool(F.relu(self.conv1(x)))
        print(f"After conv1: {x.shape}")
        x = self.pool(F.relu(self.conv2(x)))
        print(f"After conv2: {x.shape}")
        x = self.pool(F.relu(self.conv3(x)))
        print(f"After conv3: {x.shape}")
        x = x.view(x.size(0), -1)
        print(f"After flattening: {x.shape}")
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

class SimpleCNN(nn.Module):
    def __init__(self, num_classes=10, num_input_channels=1):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(num_input_channels, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)

        # fc1 input size will be determined after convolutional layers
        self.fc1 = None  # Placeholder, will be dynamically initialized later
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))

        x = x.view(x.size(0), -1)
        if self.fc1 is None:
            self.fc1 = nn.Linear(x.size(1), 128).to(x.device)  # Initialize fc1 dynamically

        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2471, 0.2435, 0.2616)

CIFAR100_MEAN = (0.5071, 0.4865, 0.4409)
CIFAR100_STD = (0.2673, 0.2564, 0.2762)

MNIST_MEAN = (0.1307,)
MNIST_STD = (0.3081,)


class _Swish(torch.autograd.Function):
    """Custom implementation of swish."""

    @staticmethod
    def forward(ctx, i):
        result = i * torch.sigmoid(i)
        ctx.save_for_backward(i)
        return result

    @staticmethod
    def backward(ctx, grad_output):
        i = ctx.saved_variables[0]
        sigmoid_i = torch.sigmoid(i)
        return grad_output * (sigmoid_i * (1 + i * (1 - sigmoid_i)))


class Swish(nn.Module):
    """Module using custom implementation."""

    def forward(self, input_tensor):
        return _Swish.apply(input_tensor)


def create_model(model_name, dataset_name="cifar10", activation_name="relu"):
    if activation_name == "relu":
        activation = nn.ReLU
    elif activation_name == "swish":
        activation = Swish
    else:
        raise NotImplementedError("Not support such activation: %s" % (activation_name))

    if dataset_name == "cifar10":
        num_classes = 10
        mean = CIFAR10_MEAN
        std = CIFAR10_STD
        adaptive_pooling = False
        num_input_channels = 3
    elif dataset_name == "cifar100":
        num_classes = 100
        mean = CIFAR100_MEAN
        std = CIFAR100_STD
        adaptive_pooling = False
        num_input_channels = 3
    elif dataset_name == "mnist":
        num_classes = 10
        mean = MNIST_MEAN
        std = MNIST_STD
        adaptive_pooling = True  # Typically adaptive pooling is better for MNIST
        num_input_channels = 1
    else:
        raise NotImplementedError("Not support dataset: %s" % (dataset_name))

    if model_name == "resnet18":
        model = ResNet(
            mean,
            std,
            num_classes=num_classes,
            depth=18,
            activation_fn=activation,
            adaptive_pooling=adaptive_pooling,
            num_input_channels=num_input_channels,
        )
    elif model_name == "cnn":
        model = SimpleCNN(
            num_classes=num_classes,
            num_input_channels=num_input_channels
        )
    else:
        raise NotImplementedError("Not support such model: %s" % (model_name))

    return model

