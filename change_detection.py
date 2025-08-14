import torch
import cv2
import numpy as np
from torchvision import transforms
import torch.nn as nn

# Siamese U-Net
class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))

class EncoderBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = ConvBlock(in_channels, out_channels)
        self.conv2 = ConvBlock(out_channels, out_channels)
        self.pool = nn.MaxPool2d(2)
    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        p = self.pool(x)
        return x, p

class DecoderBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.upconv = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.conv1 = ConvBlock(in_channels + skip_channels, out_channels)
        self.conv2 = ConvBlock(out_channels, out_channels)
    def forward(self, x, skip):
        x = self.upconv(x)
        x = torch.cat([x, skip], dim=1)
        x = self.conv1(x)
        x = self.conv2(x)
        return x

class SiameseUNet(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.encoder1a = EncoderBlock(in_channels, 64)
        self.encoder2a = EncoderBlock(64, 128)
        self.encoder3a = EncoderBlock(128, 256)
        self.encoder4a = EncoderBlock(256, 512)
        self.encoder1b = EncoderBlock(in_channels, 64)
        self.encoder2b = EncoderBlock(64, 128)
        self.encoder3b = EncoderBlock(128, 256)
        self.encoder4b = EncoderBlock(256, 512)
        self.bottleneck = ConvBlock(1024, 1024)
        self.decoder4 = DecoderBlock(1024, 512, 512)
        self.decoder3 = DecoderBlock(512, 256, 256)
        self.decoder2 = DecoderBlock(256, 128, 128)
        self.decoder1 = DecoderBlock(128, 64, 64)
        self.final_conv = nn.Conv2d(64, out_channels, kernel_size=1)
        self.sigmoid = nn.Sigmoid()
    def forward(self, x1, x2):
        e1a, p1a = self.encoder1a(x1)
        e2a, p2a = self.encoder2a(p1a)
        e3a, p3a = self.encoder3a(p2a)
        e4a, p4a = self.encoder4a(p3a)
        e1b, p1b = self.encoder1b(x2)
        e2b, p2b = self.encoder2b(p1b)
        e3b, p3b = self.encoder3b(p2b)
        e4b, p4b = self.encoder4b(p3b)
        concat_e4 = torch.cat([e4a, e4b], dim=1)
        concat_e3 = torch.cat([e3a, e3b], dim=1)
        concat_e2 = torch.cat([e2a, e2b], dim=1)
        concat_e1 = torch.cat([e1a, e1b], dim=1)
        b = self.bottleneck(torch.cat([p4a, p4b], dim=1))
        d4 = self.decoder4(b, concat_e4)
        d3 = self.decoder3(d4, concat_e3)
        d2 = self.decoder2(d3, concat_e2)
        d1 = self.decoder1(d2, concat_e1)
        out = self.sigmoid(self.final_conv(d1))
        return out

def align_images(before_img, after_img):
    before_gray = cv2.cvtColor(before_img, cv2.COLOR_BGR2GRAY)
    after_gray = cv2.cvtColor(after_img, cv2.COLOR_BGR2GRAY)
    orb = cv2.ORB_create()
    keypoints1, descriptors1 = orb.detectAndCompute(before_gray, None)
    keypoints2, descriptors2 = orb.detectAndCompute(after_gray, None)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = bf.match(descriptors1, descriptors2)
    matches = sorted(matches, key=lambda x: x.distance)
    if len(matches) > 10:
        pts1 = np.float32([keypoints1[m.queryIdx].pt for m in matches[:50]])
        pts2 = np.float32([keypoints2[m.trainIdx].pt for m in matches[:50]])
        H, _ = cv2.findHomography(pts2, pts1, cv2.RANSAC, 5.0)
        aligned_after = cv2.warpPerspective(after_img, H, (before_img.shape[1], before_img.shape[0]))
        return before_img, aligned_after
    return before_img, after_img

def detect_changes(before_path, after_path, result_path, overlay_after_path, overlay_before_path, model_name='model.pt'):
    # Загрузка аэрофотоснимков для обработки моделью
    before_img = cv2.imread(before_path)  # Изменённый
    after_img = cv2.imread(after_path)    # Исходный
    if before_img is None or after_img is None:
        raise ValueError("Не удалось загрузить один из аэрофотоснимков")
    
    # Выравнивание аэрофотоснимков
    before_img_aligned, after_img_aligned = align_images(before_img, after_img)
    
    # Подготовка для модели (размер 256x256)
    before_img_resized = cv2.resize(before_img_aligned, (256, 256))
    after_img_resized = cv2.resize(after_img_aligned, (256, 256))
    before_img_rgb = cv2.cvtColor(before_img_resized, cv2.COLOR_BGR2RGB)
    after_img_rgb = cv2.cvtColor(after_img_resized, cv2.COLOR_BGR2RGB)
    
    # Преобразование в тензоры
    transform = transforms.ToTensor()
    before_tensor = transform(before_img_rgb).unsqueeze(0)
    after_tensor = transform(after_img_rgb).unsqueeze(0)
    
    # Загрузка выбранной модели
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = SiameseUNet(in_channels=3, out_channels=1).to(device)
    model_path = f'models/{model_name}'
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    
    # Предсказание маски
    with torch.no_grad():
        output = model(before_tensor.to(device), after_tensor.to(device))
        result = (output > 0.5).float().squeeze().cpu().numpy()
    
    # Маска изменений в исходном размере
    result_img = (result * 255).astype(np.uint8)
    
    # Повторная загрузка оригинальных изображений для наложения
    original_before_img = cv2.imread(before_path)
    original_after_img = cv2.imread(after_path)
    
    # Маска для before_img
    result_img_before = cv2.resize(result_img, (original_before_img.shape[1], original_before_img.shape[0]), interpolation=cv2.INTER_NEAREST)
    mask_colored_before = cv2.cvtColor(result_img_before, cv2.COLOR_GRAY2BGR)
    mask_colored_before[:, :, 0] = 0  # Убираем синий
    mask_colored_before[:, :, 1] = 0  # Убираем зелёный
    mask_colored_before[:, :, 2] = result_img_before  # Красный для изменений
    overlay_before = cv2.addWeighted(original_before_img, 0.7, mask_colored_before, 0.3, 0)
    cv2.imwrite(overlay_before_path, overlay_before)
    
    # Маска для after_img
    result_img_after = cv2.resize(result_img, (original_after_img.shape[1], original_after_img.shape[0]), interpolation=cv2.INTER_NEAREST)
    mask_colored_after = cv2.cvtColor(result_img_after, cv2.COLOR_GRAY2BGR)
    mask_colored_after[:, :, 0] = 0  # Убираем синий
    mask_colored_after[:, :, 1] = 0  # Убираем зелёный
    mask_colored_after[:, :, 2] = result_img_after  # Красный для изменений
    overlay_after = cv2.addWeighted(original_after_img, 0.7, mask_colored_after, 0.3, 0)
    cv2.imwrite(overlay_after_path, overlay_after)
    
    # Сохранение общей маски (используем размер before для согласованности)
    cv2.imwrite(result_path, result_img_before)

if __name__ == "__main__":
    detect_changes('static/uploads/before.jpg', 'static/uploads/after.jpg', 
                   'static/results/result.jpg', 'static/results/overlay_after.jpg', 
                   'static/results/overlay_before.jpg')