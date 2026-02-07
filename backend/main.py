from fastapi import FastAPI
from module_1.routers import router as segment_router

app = FastAPI(title="U-Net Inference API")

app.include_router(router=segment_router)

@app.get("/")
def root():
    return {"message":"U-Net Inference API"}


