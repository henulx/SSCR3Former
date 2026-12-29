import numpy as np
import scipy.io as sio
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report, cohen_kappa_score
import torch
import torch.nn as nn
import torch.optim as optim
from operator import truediv
import CR3FormerDemo.cls_CR3Former_IP.get_cls_map
import time
import CR3FormerDemo.cls_CR3Former_IP.CR3Former
from collections import Counter
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import matplotlib.patheffects as PathEffects
from torch.utils.data import DataLoader, TensorDataset
from scipy.spatial import cKDTree

def loadData():
    # 读入数据
    data = sio.loadmat('..\data\img2.mat')['img2']
    labels = sio.loadmat('..\data\Indian_pines_gt.mat')['indian_pines_gt']
    return data, labels

# 对高光谱数据 X 应用 PCA 变换
def applyPCA(X, numComponents):

    newX = np.reshape(X, (-1, X.shape[2]))
    pca = PCA(n_components=numComponents, whiten=True)
    newX = pca.fit_transform(newX)
    newX = np.reshape(newX, (X.shape[0], X.shape[1], numComponents))

    return newX

# 对单个像素周围提取 patch 时，边缘像素就无法取了，因此，给这部分像素进行 padding 操作
def padWithZeros(X, margin=2):

    newX = np.zeros((X.shape[0] + 2 * margin, X.shape[1] + 2* margin, X.shape[2]))
    x_offset = margin
    y_offset = margin
    newX[x_offset:X.shape[0] + x_offset, y_offset:X.shape[1] + y_offset, :] = X

    return newX

# 在每个像素周围提取 patch ，然后创建成符合 keras 处理的格式
def createImageCubes(X, y, windowSize=5, removeZeroLabels = True):

    # 给 X 做 padding
    margin = int((windowSize - 1) / 2)
    zeroPaddedX = padWithZeros(X, margin=margin)
    # split patches
    patchesData = np.zeros((X.shape[0] * X.shape[1], windowSize, windowSize, X.shape[2]))
    patchesLabels = np.zeros((X.shape[0] * X.shape[1]))
    patchIndex = 0
    for r in range(margin, zeroPaddedX.shape[0] - margin):
        for c in range(margin, zeroPaddedX.shape[1] - margin):
            patch = zeroPaddedX[r - margin:r + margin + 1, c - margin:c + margin + 1]
            patchesData[patchIndex, :, :, :] = patch
            patchesLabels[patchIndex] = y[r-margin, c-margin]
            patchIndex = patchIndex + 1
    if removeZeroLabels:
        patchesData = patchesData[patchesLabels>0,:,:,:]
        patchesLabels = patchesLabels[patchesLabels>0]
        patchesLabels -= 1

    return patchesData, patchesLabels


def splitTrainTestSet(X, y, testRatio, randomState=346):
    X_train, X_test, y_train, y_test = train_test_split(X,
                                                        y,
                                                        test_size=testRatio,
                                                        random_state=randomState,
                                                        stratify=y)

    return X_train, X_test, y_train, y_test

# BATCH_SIZE_TRAIN = 128 #hc
BATCH_SIZE_TRAIN = 64 #ip
# BATCH_SIZE_TRAIN = 40 #sa
# BATCH_SIZE_TRAIN = 64 #LK
# BATCH_SIZE_TRAIN = 128 #UH
# BATCH_SIZE_TRAIN = 64 #pu
# BATCH_SIZE_TRAIN = 192 #fc 测试时
# BATCH_SIZE_TRAIN = 128 #fc
# BATCH_SIZE_TRAIN = 64 #bot
# BATCH_SIZE_TRAIN = 64 #for ksc on other data

def create_data_loader():
    # 地物类别
    class_num = 16
    # class_num = 13
    # class_num = 15
    # class_num = 9
    # class_num = 6
    # class_num = 20
    # class_num = 14
    # 读入数据
    X, y = loadData()
    # 用于测试样本的比例
    # test_ratio = 0.99  # fc
    # test_ratio = 0.999  # td
    # test_ratio = 0.999 #sa
    # test_ratio = 0.99  # lk
    # test_ratio = 0.999  # hc
    test_ratio = 0.95 # ip
    # test_ratio = 0.99  # uh
    # test_ratio = 0.99 #pu
    # test_ratio = 0.99 #bot
    # test_ratio = 0.99  # ksc
    # 每个像素周围提取 patch 的尺寸
    patch_size = 11 #ip
    # patch_size = 17 # pu
    # patch_size = 11 #uh
    # patch_size = 25#ksc
    # patch_size = 7 #lk
    # patch_size = 19 #hc
    # patch_size = 31 #sa
    # patch_size = 15  # td
    # patch_size = 9  # fc
    # patch_size = 13  # bot
    # 使用 PCA 降维，得到主成分的数量
    pca_components = 30

    print('Hyperspectral data shape: ', X.shape)
    print('Label shape: ', y.shape)

    print('\n... ... PCA tranformation ... ...')
    X_pca = applyPCA(X, numComponents=pca_components)
    # high_pca = applyPCA(high, numComponents=pca_components)
    # X_pca = X_pca + high_pca
    print('Data shape after PCA: ', X_pca.shape)

    print('\n... ... create data cubes ... ...')
    X_pca, y_all = createImageCubes(X_pca, y, windowSize=patch_size)
    # high_pca, high_y_all = createImageCubes(high_pca, y, windowSize=patch_size)
    print('Data cube X shape: ', X_pca.shape)
    print('Data cube y shape: ', y.shape)

    print('\n... ... create train & test data ... ...')
    Xtrain, Xtest, ytrain, ytest = splitTrainTestSet(X_pca, y_all, test_ratio)
    print('Xtrain shape: ', Xtrain.shape)
    print('Xtest  shape: ', Xtest.shape)

    # 改变 Xtrain, Ytrain 的形状，以符合 keras 的要求
    X = X_pca.reshape(-1, patch_size, patch_size, pca_components, 1)
    Xtrain = Xtrain.reshape(-1, patch_size, patch_size, pca_components, 1)
    Xtest = Xtest.reshape(-1, patch_size, patch_size, pca_components, 1)
    print('before transpose: Xtrain shape: ', Xtrain.shape)
    print('before transpose: Xtest  shape: ', Xtest.shape)

    # 为了适应 pytorch 结构，数据要做 transpose
    X = X.transpose(0, 4, 3, 1, 2)
    Xtrain = Xtrain.transpose(0, 4, 3, 1, 2)
    Xtest = Xtest.transpose(0, 4, 3, 1, 2)
    print('after transpose: Xtrain shape: ', Xtrain.shape)
    print('after transpose: Xtest  shape: ', Xtest.shape)

    # 创建train_loader和 test_loader
    X = TestDS(X, y_all)
    trainset = TrainDS(Xtrain, ytrain)
    testset = TestDS(Xtest, ytest)
    train_loader = torch.utils.data.DataLoader(dataset=trainset,
                                               batch_size=BATCH_SIZE_TRAIN,
                                               shuffle=True,
                                               num_workers=0,
                                               )
    test_loader = torch.utils.data.DataLoader(dataset=testset,
                                               batch_size=BATCH_SIZE_TRAIN,
                                               shuffle=False,
                                               num_workers=0,
                                              )
    all_data_loader = torch.utils.data.DataLoader(dataset=X,
                                                batch_size=BATCH_SIZE_TRAIN,
                                                shuffle=False,
                                                num_workers=0,
                                              )

    return train_loader, test_loader, all_data_loader, y

""" Training dataset"""

class TrainDS(torch.utils.data.Dataset):

    def __init__(self, Xtrain, ytrain):

        self.len = Xtrain.shape[0]
        self.x_data = torch.FloatTensor(Xtrain)
        self.y_data = torch.LongTensor(ytrain)

    def __getitem__(self, index):

        # 根据索引返回数据和对应的标签
        return self.x_data[index], self.y_data[index]
    def __len__(self):

        # 返回文件数据的数目
        return self.len

""" Testing dataset"""

class TestDS(torch.utils.data.Dataset):

    def __init__(self, Xtest, ytest):

        self.len = Xtest.shape[0]
        self.x_data = torch.FloatTensor(Xtest)
        self.y_data = torch.LongTensor(ytest)

    def __getitem__(self, index):

        # 根据索引返回数据和对应的标签
        return self.x_data[index], self.y_data[index]

    def __len__(self):

        # 返回文件数据的数目
        return self.len

def train(train_loader, epochs):

    # 使用GPU训练，可以在菜单 "代码执行工具" -> "更改运行时类型" 里进行设置
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    # 网络放到GPU上
    net = CR3FormerDemo.cls_CR3Former_IP.CR3Former.SSFTTnet().to(device)
    # 交叉熵损失函数
    criterion = nn.CrossEntropyLoss()
    # 初始化优化器
    optimizer = optim.Adam(net.parameters(), lr=0.001)#IP LK
    # optimizer = optim.Adam(net.parameters(), lr=0.0008)#hc fc
    # 开始训练
    total_loss = 0
    for epoch in range(epochs):
        net.train()
        for i, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            # 正向传播 +　反向传播 + 优化
            # 通过输入得到预测的输出
            outputs = net(data)
            # 计算损失函数
            loss = criterion(outputs, target)
            # 优化器梯度归零
            optimizer.zero_grad()
            # 反向传播
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print('[Epoch: %d]   [loss avg: %.4f]   [current loss: %.4f]' % (epoch + 1,
                                                                         total_loss / (epoch + 1),
                                                                         loss.item()))

    print('Finished Training')

    return net, device

def test(device, net, test_loader):
    count = 0
    # 模型测试
    net.eval()
    y_pred_test = 0
    y_test = 0
    for inputs, labels in test_loader:
        inputs = inputs.to(device)
        outputs = net(inputs)
        outputs = np.argmax(outputs.detach().cpu().numpy(), axis=1)
        if count == 0:
            y_pred_test = outputs
            y_test = labels
            count = 1
        else:
            y_pred_test = np.concatenate((y_pred_test, outputs))
            y_test = np.concatenate((y_test, labels))

    return y_pred_test, y_test

def AA_andEachClassAccuracy(confusion_matrix):

    list_diag = np.diag(confusion_matrix)
    list_raw_sum = np.sum(confusion_matrix, axis=1)
    each_acc = np.nan_to_num(truediv(list_diag, list_raw_sum))
    average_acc = np.mean(each_acc)
    return each_acc, average_acc

def acc_reports(y_test, y_pred_test):

    target_names = ['Alfalfa', 'Corn-notill', 'Corn-mintill', 'Corn'
        , 'Grass-pasture', 'Grass-trees', 'Grass-pasture-mowed',
                    'Hay-windrowed', 'Oats', 'Soybean-notill', 'Soybean-mintill',
                    'Soybean-clean', 'Wheat', 'Woods', 'Buildings-Grass-Trees-Drives',
                    'Stone-Steel-Towers']
    # target_names = ['Apple trees', 'Buildings', 'Ground', 'Woods', 'Vineyard', 'Roads']
    # target_names = ['Healthy-grass','Stressed-grass','Synthetic-grass','Trees','Soil','Water','Residential','Commercial',
    #                 'Road','Highway','Railway','Parking-Lot 1','Parking-Lot 2','Tennis-Court','Running-Track']
    # target_names = ['Scrub', 'Willow swamp', 'Cabbage plam hammock', 'Cabbage palm/oak', 'Slash pine',
    #                 'Oak/broadleaf hammock', 'Hardwood swamp',
    #                                       'Graminoid marsh','Spartina marsh','Cattail marsh','Salt marsh','Muld flats','Water']
    # target_names = ['Corn','Cotton','Sesame','Broad-leaf soybean', 'Narrow-leaf soybean','Rice','Water',
    #                     'Roads and houses','Mixed weed']
    # target_names = ['Crops 1','Bare Soil','Shrubs','Playground track','Road','Trees','Crops 2',
    #                 'Shadow','Concrete floor','Concrete roof','Caigang watt roof','Cars',
    #                 'Asphalt roof','Grass','Glazed tile roof','Clay tile roof','Special material',
    #                 'Piazza area','White tile floor','Black tile floor']
    # target_names = ['Water','Hippo grass','Floodplain grasses 1','Floodplain grasses 2','Reeds','Riparian','Firescar','Island interior','Acacia woodlands',
    # 'Acacia shrublands','Acacia grasslands','Short mopane','Mixed mopane','Exposed soils']
    classification = classification_report(y_test, y_pred_test, digits=4, target_names=target_names)
    oa = accuracy_score(y_test, y_pred_test)
    confusion = confusion_matrix(y_test, y_pred_test)
    each_acc, aa = AA_andEachClassAccuracy(confusion)
    kappa = cohen_kappa_score(y_test, y_pred_test)

    return classification, oa*100, confusion, each_acc*100, aa*100, kappa*100

class ActivationOutputData():
    # Network outputs
    outputs = None
    def __init__(self, layer):
        # Register the callback function on the (layer_num) layer of the model and pass in the processing function.
        self.hook = layer.register_forward_hook(self.hook_fn)
    def hook_fn(self, module, inputs, outputs):
        self.outputs = outputs.cpu()
    def remove(self):
        # Called by a callback handle, used to remove the callback function from the network layer.
        self.hook.remove()

if __name__ == '__main__':

        train_loader, test_loader, all_data_loader, y_all = create_data_loader()
        tic1 = time.perf_counter()
        ITER = 10
        KAPPA = []
        OA = []
        AA = []
        TRAINING_TIME = []
        TESTING_TIME = []
        TOTAL_TIME = []
        CLASSES_NUM = 16
        ELEMENT_ACC = np.zeros((ITER, CLASSES_NUM))
        for index_iter in range(10):
            print("iter:", index_iter)
            net, device = train(train_loader, epochs=75)
            print('cliqueNet parameters:', sum(param.numel() for param in net.parameters()))
            # 只保存模型参数
            torch.save(net.state_dict(), 'cls_params/CR3Former_params.pth')
            toc1 = time.perf_counter()
            tic2 = time.perf_counter()
            y_pred_test, y_test = test(device, net, test_loader)
            toc2 = time.perf_counter()
            # 评价指标
            classification, oa, confusion, each_acc, aa, kappa = acc_reports(y_test, y_pred_test)
            classification = str(classification)
            Training_Time = toc1 - tic1
            Test_time = toc2 - tic2
            KAPPA.append(kappa)
            OA.append(oa)
            AA.append(aa)
            TRAINING_TIME.append(Training_Time)
            TESTING_TIME.append(Test_time)
            TOTAL_TIME.append(Training_Time + Test_time)
            ELEMENT_ACC[index_iter, :] = each_acc

    # %% md

    ## t-SNE Visualization

    # %%

    # def scatter(x, colors, num_classes=9):
    #     # palette = np.array([[192, 192, 192], [0, 255, 1], [0, 255, 255], [0, 128, 1], [255, 0, 254],
    #     #                     [165, 82, 40], [129, 0, 127], [255, 0, 0], [255, 255, 0]]) / 255.
    #     palette = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 0],
    #                         [255, 0, 255], [0, 255, 255], [200, 100, 0], [0, 200, 100],
    #                         [100, 0, 200],[200, 0, 100],[100, 200, 0],[0, 100, 200],[150, 75, 75],
    #                         [75, 150, 75],[75, 75, 150],[255, 100, 100]]) / 255.
    #
    #     # We create a scatter plot.
    #     fig = plt.figure(figsize=(8, 8))
    #     ax = plt.subplot(aspect='equal')
    #     sc = ax.scatter(x[:, 0], x[:, 1], lw=0, s=40, c=palette[colors.astype(np.int_)])
    #     plt.xlim(-25, 25)
    #     plt.ylim(-25, 25)
    #     ax.axis('off')
    #     ax.axis('tight')
    #
    #     # We add the labels for each digit.
    #     txts = []
    #     for i in range(num_classes):
    #         # Position of each label.
    #         xtext, ytext = np.median(x[colors == i, :], axis=0)
    #         txt = ax.text(xtext, ytext, str(i + 1), fontsize=24)
    #         txt.set_path_effects([PathEffects.Stroke(linewidth=5, foreground="w"), PathEffects.Normal()])
    #         txts.append(txt)
    #     fig.savefig('./tsne_OUR.png', bbox_inches='tight')


    # %%

    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    #
    # test_codings = []
    # test_tar = []
    # for batch_idx, (image, label) in enumerate(test_loader):
    #     with torch.no_grad():
    #         image = image.to(device)
    #         label = label.to(device)
    #         final_features = ActivationOutputData(net)  # (1, 400, 8)
    #         _ = net(image)
    #         final_features.remove()
    #     test_codings.append(final_features.outputs.cpu().data)
    #     test_tar.append(label.cpu().data)
    #
    # x_test = torch.concat(test_codings)
    # y_test = torch.concat(test_tar)
    #
    # x_test_numpy = x_test.numpy()
    # y_test_numpy = y_test.numpy()
    #
    # # %%
    #
    # tsne_proj = TSNE(random_state=42).fit_transform(x_test_numpy)
    #
    # scatter(tsne_proj, y_test_numpy)

