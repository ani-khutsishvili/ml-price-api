from pydantic import BaseModel, Field


class HousingFeatures(BaseModel):
    MedInc: float = Field(gt=0, description="Median income in block group ($10,000s)")
    HouseAge: float = Field(ge=0, le=100, description="Median house age in years")
    AveRooms: float = Field(gt=0, description="Average rooms per household")
    AveBedrms: float = Field(gt=0, description="Average bedrooms per household")
    Population: float = Field(gt=0, description="Block group population")
    AveOccup: float = Field(gt=0, description="Average household members")
    Latitude: float = Field(ge=-90, le=90)
    Longitude: float = Field(ge=-180, le=180)


class PredictionResponse(BaseModel):
    predicted_value_100k: float
    predicted_value_usd: float