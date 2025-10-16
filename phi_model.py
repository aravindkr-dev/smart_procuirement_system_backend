"""
PHI (Procurement Heuristic Intelligence) Model

Advanced AI-based procurement recommendation system that integrates price forecasts,
market sentiment, and historical data to provide actionable purchasing recommendations.
"""

import numpy as np
import pandas as pd
import math
from typing import Dict, List, Tuple, Optional
from datetime import datetime, timedelta

class PHIModel:
    """
    PHI Model for Smart Procurement System
    
    Combines forecast data, sentiment analysis, and historical pricing
    to generate intelligent purchasing recommendations.
    """
    
    def __init__(self):
        self.confidence_threshold = 0.65
        self.high_volatility_threshold = 0.2
        self.significant_price_change = 0.05
        
    def analyze(
        self, 
        material: str,
        forecast_data: Dict,
        sentiment_data: Dict,
        historical_data: pd.DataFrame,
        market_factors: Optional[Dict] = None
    ) -> Dict:
        """
        Generate comprehensive procurement recommendation
        
        Args:
            material: Name of the material
            forecast_data: Dictionary containing price forecast data
            sentiment_data: Dictionary containing market sentiment analysis
            historical_data: DataFrame with historical price data
            market_factors: Optional additional market factors to consider
            
        Returns:
            Dictionary with procurement recommendation
        """
        # Extract required data and handle NaN values
        historical_prices = historical_data['y'].tolist()
        historical_prices = [p for p in historical_prices if not (math.isnan(p) or math.isinf(p))]
        
        # Handle edge case of no valid historical prices
        if not historical_prices:
            return {
                "material": material,
                "action": "INSUFFICIENT_DATA",
                "confidence": 0.0,
                "optimal_timing": None,
                "price_prediction": None,
                "reasoning": "Insufficient valid historical data to make recommendation.",
                "alternative_materials": [],
                "analysis": {
                    "price_trend": None,
                    "price_volatility": None,
                    "current_price": None,
                    "average_price": None,
                    "sentiment": sentiment_data.get('sentiment', 'NEUTRAL'),
                    "sentiment_score": sentiment_data.get('compound_score', 0)
                }
            }
        
        current_price = historical_prices[-1]
        avg_price = np.mean(historical_prices)
        
        # Safe calculation of volatility to prevent division by zero
        if avg_price > 0:
            price_volatility = np.std(historical_prices) / avg_price
        else:
            price_volatility = 0.0
        
        # Analyze price trajectory - with safety checks
        future_prices = forecast_data.get('predictions', [])
        future_dates = forecast_data.get('dates', [])
        
        # Handle invalid forecast data
        if not future_prices or len(future_prices) < 2:
            return {
                "material": material,
                "action": "INSUFFICIENT_FORECAST",
                "confidence": 0.0,
                "optimal_timing": None,
                "price_prediction": None,
                "reasoning": "Insufficient forecast data to make recommendation.",
                "alternative_materials": [],
                "analysis": {
                    "price_trend": None,
                    "price_volatility": price_volatility,
                    "current_price": current_price,
                    "average_price": avg_price,
                    "sentiment": sentiment_data.get('sentiment', 'NEUTRAL'),
                    "sentiment_score": sentiment_data.get('compound_score', 0)
                }
            }
        
        # Calculate price trend safely
        if future_prices[0] != 0 and not math.isnan(future_prices[0]) and not math.isinf(future_prices[0]) and \
           not math.isnan(future_prices[-1]) and not math.isinf(future_prices[-1]):
            price_trend = future_prices[-1] / future_prices[0] - 1  # Percentage change
        else:
            price_trend = 0.0
        
        # Get sentiment information with defaults
        sentiment = sentiment_data.get('sentiment', 'NEUTRAL')
        sentiment_score = sentiment_data.get('compound_score', 0)
        
        # Generate recommendation
        action, confidence, reasoning, best_buy_index = self._decision_matrix(
            price_trend, sentiment, price_volatility, future_prices
        )
        
        # Find alternative materials
        alternatives = self._find_alternatives(material)
        
        # Calculate optimal purchase date
        optimal_timing = future_dates[best_buy_index]
        
        # Create full recommendation
        recommendation = {
            "material": material,
            "action": action,
            "confidence": min(0.95, confidence),  # Cap at 95% confidence
            "optimal_timing": optimal_timing,
            "price_prediction": future_prices[best_buy_index],
            "reasoning": reasoning,
            "alternative_materials": alternatives,
            "analysis": {
                "price_trend": price_trend,
                "price_volatility": price_volatility,
                "current_price": current_price,
                "average_price": avg_price,
                "sentiment": sentiment,
                "sentiment_score": sentiment_score
            }
        }
        
        return recommendation
    
    def _decision_matrix(
        self, 
        price_trend: float, 
        sentiment: str,
        price_volatility: float,
        future_prices: List[float]
    ) -> Tuple[str, float, str, int]:
        """
        Apply the PHI decision matrix to determine recommendation
        
        Args:
            price_trend: Calculated price trend (percentage)
            sentiment: Sentiment label (BULLISH, BEARISH, NEUTRAL)
            price_volatility: Calculated price volatility
            future_prices: List of forecasted prices
            
        Returns:
            Tuple of (action, confidence, reasoning, best_buy_index)
        """
        # PHI Decision Matrix:
        # - If price trending down + bearish sentiment = WAIT
        # - If price trending down + bullish sentiment = EVALUATE (could be a temporary dip)
        # - If price trending up + bearish sentiment = SMALL PURCHASE (hedge against potential reversal)
        # - If price trending up + bullish sentiment = BUY
        # - Neutral sentiment defers to price trajectory
        
        if price_trend < -self.significant_price_change:  # Significant price decrease expected
            best_buy_index = np.argmin(future_prices)
            action = "WAIT"
            reasoning = "Prices expected to decrease. Optimal strategy is to wait for better pricing."
            confidence = 0.7 + (0.2 * abs(price_trend))
            
            # If sentiment is bullish despite price decrease, might be temporary
            if sentiment == "BULLISH":
                action = "SMALL BUY"
                reasoning = "Prices trending down but positive sentiment indicates potential reversal. Consider small strategic purchases."
                confidence = 0.6
                
        elif price_trend > self.significant_price_change:  # Significant price increase expected
            best_buy_index = 0  # Buy immediately before prices rise
            action = "BUY"
            reasoning = "Prices expected to increase. Recommend immediate procurement before price rise."
            confidence = 0.7 + (0.2 * price_trend)
            
            # If sentiment is bearish despite price increase, be cautious
            if sentiment == "BEARISH":
                action = "SMALL BUY"
                reasoning = "Prices trending up but negative sentiment indicates potential risks. Consider diversified purchasing strategy."
                confidence = 0.6
        else:
            # Stable prices - defer to sentiment
            best_buy_index = len(future_prices) // 2
            if sentiment == "BULLISH":
                action = "BUY"
                reasoning = "Stable prices with positive market sentiment. Good opportunity for strategic procurement."
                confidence = 0.65
            elif sentiment == "BEARISH":
                action = "HOLD"
                reasoning = "Stable prices but negative market sentiment. Hold current inventory and wait for clearer signals."
                confidence = 0.65
            else:
                action = "MAINTAIN"
                reasoning = "Stable prices and neutral market sentiment. Maintain regular procurement schedule."
                confidence = 0.6
        
        # Factor in price volatility
        if price_volatility > self.high_volatility_threshold:  # High volatility
            confidence = max(0.5, confidence - 0.15)
            reasoning += " High price volatility detected - consider hedging strategies."
            
        return action, confidence, reasoning, best_buy_index
    
    def _find_alternatives(self, material: str) -> List[str]:
        """Find alternative materials (placeholder - would need to be implemented with proper data source)"""
        # In a real implementation, this would query a database or use a more sophisticated matching algorithm
        # This is just a placeholder returning some example materials
        example_alternatives = {
            "Rubber Price": ["Synthetic Rubber Price", "Plastic Price"],
            "Cotton Price": ["Polyester Price", "Wool Price"],
            "Coarse wool Price": ["Fine wool Price", "Cotton Price"]
        }
        
        return example_alternatives.get(material, [])

# Example usage
# phi = PHIModel()
# recommendation = phi.analyze(material, forecast_data, sentiment_data, historical_data)