from fastapi import APIRouter

from schemas import IrisRequest, IrisResponse
import utils

iris_router = APIRouter(prefix="/iris")

@iris_router.post("/predict", response_model=IrisResponse)
async def predict_iris(request: IrisRequest):
    features = [
        request.sepal_length,
        request.sepal_width,
        request.petal_length,
        request.petal_width
    ]
    return await utils.predict_iris(features) 
