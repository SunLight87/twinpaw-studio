from PIL import Image, ImageDraw

im = Image.new("RGB", (480, 600), (249, 248, 244))
dr = ImageDraw.Draw(im)
dr.rectangle([28, 24, 452, 576], outline=(190, 186, 178), width=2)
dr.rectangle([60, 54, 420, 92], fill=(32, 34, 38))
for y in range(125, 490, 28):
    w1 = 170 if (y // 28) % 2 == 0 else 230
    dr.rectangle([60, y, 60 + w1, y + 10], fill=(70, 72, 78))
    dr.rectangle([340, y, 420, y + 10], fill=(90, 92, 98))
dr.line([60, 510, 420, 510], fill=(40, 40, 40), width=3)
dr.rectangle([60, 526, 210, 544], fill=(200, 85, 49))
dr.rectangle([310, 526, 420, 544], fill=(32, 34, 38))
im.save("d:/bisai/petfinder/web/public/samples/sample_ood_receipt.png")
print("Generated sample_ood_receipt.png cleanly.")
