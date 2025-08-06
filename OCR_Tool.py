# -*- coding: utf-8 -*-

"""
@ Donut Transformer
MIT license

Copyright (c) 2022-present NAVER Corp.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or
 substantial portions of the Software.

"""

"""
@EasyOCR 
Apache 2.0 license

  Copyright 2025 JaidedAI

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
"""

"""
@Tesseract OCR
Copyright 2025 tesseract-ocr

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
"""

import os
import sys
import numpy as np
from PIL import Image
import cv2
import pytesseract
from skimage.transform import radon
import easyocr
import pypdfium2 as pdfium
import warnings
import argparse
import re
from transformers import DonutProcessor, VisionEncoderDecoderModel
import torch
import pytesseract
from huggingface_hub import login

warnings.filterwarnings("ignore", category=Warning) 

class OCR:
    
    def __init__(self, file_path):
        self.tesseract_file_path =  "your-tesseract-file-path"
        self.file_path = file_path

    def __call__(self):
        print("OCR classi cagirildi...")
        user = self.login_to_huggingface()
        donut_processor, donut_model = self.download_donut_model()
        content = self.convert_array_to_image(self.read_file())
        results = self.run_donut_model(donut_processor, donut_model, content)
            
        
        recognized_text = self.get_text()
        
        return recognized_text, results
    
    def login_to_huggingface(self):
        user = login(token="your-huggingface-token")
        return user
    
    def download_donut_model(self):
        processor = DonutProcessor.from_pretrained("naver-clova-ix/donut-base-finetuned-docvqa")
        model = VisionEncoderDecoderModel.from_pretrained("naver-clova-ix/donut-base-finetuned-docvqa")
        return processor, model    
    
    def run_donut_model(self, processor, model, image):
        result_lst = []
        questions = {
            "key": "questions"
        }
        device = "cpu" 
        for key in questions.keys():
            question = f"What is {questions[key]}?"
            task_prompt = "<s_docvqa><s_question>{user_input}</s_question><s_answer>"
            prompt = task_prompt.replace("{user_input}", question)
            
            decoder_input_ids = processor.tokenizer(prompt, add_special_tokens=False, return_tensors="pt").input_ids
            
            pixel_values = processor(image, return_tensors="pt").pixel_values

            outputs = model.generate(
                pixel_values.to(device),
                decoder_input_ids=decoder_input_ids.to(device),
                max_length=model.decoder.config.max_position_embeddings,
                pad_token_id=processor.tokenizer.pad_token_id,
                eos_token_id=processor.tokenizer.eos_token_id,
                use_cache=True,
                bad_words_ids=[[processor.tokenizer.unk_token_id]],
                return_dict_in_generate=True,
            )

            sequence = processor.batch_decode(outputs.sequences)[0]
            sequence = sequence.replace(processor.tokenizer.eos_token, "").replace(processor.tokenizer.pad_token, "")
            sequence = re.sub(r"<.*?>", "", sequence, count=1).strip()  # remove first task start token
            print(f"{questions[key]}: {processor.token2json(sequence)}")
            result_lst.append(f"{questions[key]}: {processor.token2json(sequence)}")
            return result_lst
    
    def convert_array_to_image(self, open_cv_image):
        return Image.fromarray(open_cv_image)
    
    
    def initialize_ocr(self):
        try:
            pytesseract.pytesseract.tesseract_cmd = self.tesseract_file_path
            print("Tesseract.exe path found...")
        except TesseractNotFoundError:
            print("Tesseract path is not correct!")
    
    def read_file(self):
        filename = self.file_path
        file_to_process = Image.open(filename)
        if "tiff" in filename:
            gray = np.array(file_to_process, dtype="uint8")
            gray*=255
        elif "pdf" in filename:
            pdf = pdfium.PdfDocument(file_path)
            page_1 = pdf[0]
            image = page_1.render(scale=3).to_pil()
            open_cv_image = np.array(image)
            open_cv_image = open_cv_image[:, :, ::-1].copy()
            gray = cv2.cvtColor(open_cv_image, cv2.COLOR_BGR2GRAY)
        else:
            img = np.array(file_to_process, dtype="uint8")
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return gray
    
    def radonDeskew(self, gray):
        grayscale = gray.copy()
        h, w = gray.shape
        grayscale = grayscale - np.mean(grayscale)
        sinogram = radon(grayscale)
        r = np.array([np.sqrt(np.mean(np.abs(line) ** 2)) for line in sinogram.transpose()])
        rotation = np.argmax(r)
        return 90 - rotation
    
    def rotateImage(self, gray, angle:float):
        new_image = gray.copy()
        (h, w) = new_image.shape[:2]
        center = (w/2, h/2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        new_image = cv2.warpAffine(new_image, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        return new_image
    
    def deskewImage(self, gray, angle):
        angle = self.radonDeskew(gray)
        return self.rotateImage(gray, -1.0*angle)
    
    def cropImage(self, img):
        return img
    
    def process_image(self):
        gray = self.read_file()
        angle = self.radonDeskew(gray)
        print("Tilt Angle: ", angle)
        deskewedImage = self.deskewImage(gray, angle)
        cropped_image = self.cropImage(deskewedImage)
        _, binary_image = cv2.threshold(cropped_image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        kernel = np.ones((5, 5), np.uint8)
        closed_image = cv2.morphologyEx(binary_image, cv2.MORPH_CLOSE, kernel)


        img2 = cropped_image.copy()
        #cropped_image = cv2.GaussianBlur(closed_image, (5, 5), 0)


        cropped_image = cv2.adaptiveThreshold(cropped_image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 201, 5)
        ret, thresh = cv2.threshold(cropped_image, 0, 255, cv2.THRESH_OTSU | cv2.THRESH_BINARY_INV)

        rect_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (20,40))
        dilation = cv2.dilate(thresh, rect_kernel, iterations=1)

        contours, hierarchy = cv2.findContours(dilation, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        return img2, contours

    def get_text(self):
        text_list = []
        processed_image = self.process_image()
        contours_obtained = processed_image[1]
        contours = sorted(contours_obtained, key = cv2.contourArea, reverse=True)

        x, y, w, h = cv2.boundingRect(contours[0])
        contour_cropped = processed_image[0][y:y+h, x:x+w]
        reader = easyocr.Reader(["tr"], gpu=False, model_storage_directory="your-easyocr-model-path")
        unsorted_detected_boxes = reader.detect(contour_cropped)
        detected_boxes = unsorted_detected_boxes[0][0]

        results_easyocr = []
        results_tesseract = []
        for box in detected_boxes:
            original_copy = contour_cropped.copy()
            cropped_box = original_copy[box[2]:box[3], box[0]:box[1]]
            try:
                results_easyocr.append(reader.recognize(cropped_box))
            except Exception as e:
                results_easyocr.append([([""],
                                        '',
                                        np.float64(0))])
            try:
                res_tesseract = pytesseract.image_to_data(cropped_box, lang="langugage-preference", config="--psm 7", output_type="data.frame")
                res_tesseract = res_tesseract.dropna(subset=["text"])
                results_tesseract.append([" ".join([str(i) for i in res_tesseract["text"]]), np.array(res_tesseract["conf"].tolist()).mean()])
            except Exception as e:
                results_tesseract.append(["", np.float64(0)])

        for i in range(len(results_tesseract)):
            try:
                conf_tesseract = results_tesseract[i][1]
            except Exception as e:
                conf_tesseract = 0
            try:
                conf_easyocr = results_easyocr[i][-1][2]*100.0 + np.float64(2)
            except Exception as e:
                conf_easyocr = 0
            try:
                if conf_tesseract > conf_easyocr+2:
                    text_list.append(results_tesseract[i][0])
                    total_tesseract += 1
                else:
                    text_list.append(results_easyocr[i][-1][1])
                    total_easyocr += 1
            except Exception as e:
                pass
        return " ".join(text_list)

def call_OCR(file_pth, output_path):
    if output_path != "None":
        if output_path[-1] != "/":
            output_path = output_path + "/"
    else:
        if "Results" not in os.listdir("/".join(file_path.split("/")[:-1])):
            os.mkdir("/".join(file_path.split("/")[:-1]) + "/Results")
        output_path = "/".join(file_pth.split("/")[:-1])+"/Results/"
            
    ocr_instance = OCR(file_pth)
    ocr_instance.initialize_ocr()
    recognized_text, docvqa_answer = ocr_instance()
    recognized_text = re.sub(r'\s+', ' ', recognized_text)
    txt_file = open(output_path+file_pth.split("/")[-1].split(".")[0]+".txt", "a", encoding="utf-8")
    txt_file.write(recognized_text)
    txt_file.close()
    txt_file = open(output_path+file_pth.split("/")[-1].split(".")[0]+"_docvqa.txt", "a", encoding="utf-8")
    txt_file.write(str(docvqa_answer))
    txt_file.close()
    return recognized_text, docvqa_answer

def Run_program(file_path, output_path):
    sys.stdout = open(os.devnull, "w")
    sys.stderr = open(os.devnull, "w")
    file_path = file_path.replace("\\", "/")
    output_path = output_path.replace("\\", "/")
    print("File Path: ", file_path.split("/")[-1])   
    
    try:
        os.listdir(file_path)
        file_type = "folder"
    except NotADirectoryError:
        file_type = "file"
    
    if file_type == "folder":
        for item in os.listdir(file_path):
            if ".tif" in item or ".tiff"  or ".pdf" in item:                    
                call_OCR(file_path+"/"+item, output_path)
            else:
                print("Unknown File Type")
                raise("UnknownFileTypeError")
    else:
        call_OCR(file_path, output_path)
        pass
    
parser = argparse.ArgumentParser()
parser.add_argument("--i", required=True)
parser.add_argument("--o", required=False, default="None")
args = parser.parse_args()
file_path = args.i
output_path = args.o

Run_program(file_path, output_path)

