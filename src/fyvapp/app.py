import streamlit as st
import torch
from torchvision import transforms
from PIL import Image
from model import ResNet, BasicBlock, ClassificationHead

fruit_classes = [
    'manzana',
    'plátano',
    'betabel',
    'pimiento',
    'col',
    'chile/pimiento',
    'zanahoria',
    'coliflor',
    'chile',
    'maíz',
    'pepino',
    'berenjena',
    'ajo',
    'jengibre',
    'uvas',
    'jalapeño',
    'kiwi',
    'lima',
    'lechuga',
    'mango',
    'cebolla',
    'naranaj',
    'paprika',
    'pera',
    'chicharo',
    'piña',
    'granada',
    'papa',
    'rábano',
    'soya',
    'espinaca',
    'maíz amarillo',
    'camote',
    'jitomate',
    'nabo',
    'sandía',
]


@st.cache_resource
def load_model():
    model_path = "src/model/favir_resnet18.pth" 
    
    model = torch.load(model_path, map_location=torch.device('cpu'), weights_only=False) 
    model.eval()
    return model

def get_transforms():
    return transforms.Compose([
        transforms.Resize(150),
        transforms.CenterCrop(128),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.3, 0.3, 0.3])
    ])

def predict(image, model, transform):
    pil_image = Image.open(image)
    pil_image = pil_image.convert("RGB")
    
    input_tensor = transform(pil_image).unsqueeze(0)
    
    with torch.no_grad():
        output = model(input_tensor)
        
    probabilities = torch.nn.functional.softmax(output, dim=1)
    
    predicted_index = torch.argmax(probabilities).item()

    predicted_class = fruit_classes[predicted_index]
    confidence = probabilities[0][predicted_index].item() * 100
    
    return predicted_class, confidence

def resize_image_to_width(img, new_width=400):
    original_width, original_height = img.size
    
    aspect_ratio = original_height / original_width
    new_height = int(new_width * aspect_ratio)
    new_size = (new_width, new_height)
    
    resized_img = img.resize(new_size)
    return resized_img


st.title("Clasificador de frutas y verduras.")
st.write("### App para clasificar imágenes de frutas y verduras.")
st.write("Proyecto final de la clase de redes neuronales.")
st.write("Utiliza un modelo de _deep learning_ basado en Resnet18.")

uploaded_file = st.file_uploader("#### Sube una imagen de una fruta o verdura.", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:

    image = Image.open(uploaded_file)
    st.image(resize_image_to_width(image), caption='Imagen cargada', width="content")
    st.write("")
    st.write("### Clasificando ...")
    
    try:
        model = load_model()
        transform = get_transforms()
        
        predicted_class, confidence = predict(uploaded_file, model, transform)
        
        st.success(f"Predicción: **{predicted_class}**")
        st.info(f"Certeza: **{confidence:.2f}%**")
        
    except Exception as e:
        st.error(f"Ocurrió un error durante la predicción {e}")
