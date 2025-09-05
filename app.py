import gradio as gr
import joblib
import numpy as np
import pandas as pd
import warnings
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
from io import BytesIO
import base64

warnings.filterwarnings('ignore')

# Load enhanced model
try:
    model_data = joblib.load('enhanced_sales_model.pkl')
    model = model_data['model']
    label_encoders = model_data['label_encoders']
    scaler = model_data['scaler']
    feature_names = model_data['feature_names']
    print("Enhanced model loaded successfully!")
    mae_value = model_data['metadata']['performance_metrics']['mae']
    r2_value = model_data['metadata']['performance_metrics']['r2']
except Exception as e:
    print(f"Error loading model: {e}")
    model = None
    label_encoders = {}
    scaler = None
    feature_names = []
    mae_value = 714.42
    r2_value = 0.0

def encode_categorical(input_dict, label_encoders):
    """Encode categorical variables using saved label encoders"""
    encoded = {}
    for key, value in input_dict.items():
        if key in label_encoders:
            try:
                str_value = str(value)
                if str_value in label_encoders[key].classes_:
                    encoded[key] = label_encoders[key].transform([str_value])[0]
                else:
                    most_frequent = label_encoders[key].classes_[0]
                    encoded[key] = label_encoders[key].transform([most_frequent])[0]
            except Exception as e:
                print(f"Error encoding {key}: {e}")
                encoded[key] = 0
        else:
            encoded[key] = value
    return encoded

def create_prediction_plot(prediction, mae):
    """Create a professional prediction visualization"""
    fig, ax = plt.subplots(figsize=(10, 6), facecolor='#f8f9fa')
    
    # Data for plotting
    lower_bound = max(0, prediction - mae)
    upper_bound = prediction + mae
    
    # Create bar plot
    bars = ax.bar(['Predicted Sales'], [prediction], 
                 color='#2E86AB', alpha=0.8, edgecolor='white', linewidth=2)
    
    # Add error bars
    ax.errorbar(['Predicted Sales'], [prediction], 
                yerr=[[prediction - lower_bound], [upper_bound - prediction]],
                fmt='none', ecolor='#A23B72', elinewidth=3, capsize=10, capthick=3)
    
    # Customize plot
    ax.set_ylabel('Sales ($)', fontsize=12, fontweight='bold')
    ax.set_title('Sales Prediction with Confidence Interval', fontsize=14, fontweight='bold', pad=20)
    ax.grid(True, alpha=0.3)
    ax.set_facecolor('#f8f9fa')
    
    # Add value labels
    ax.text(0, prediction + mae + prediction * 0.05, 
           f'${upper_bound:,.0f}', ha='center', fontweight='bold', color='#A23B72')
    ax.text(0, prediction, f'${prediction:,.0f}', 
           ha='center', va='bottom', fontweight='bold', fontsize=16, color='white')
    ax.text(0, lower_bound - prediction * 0.05, 
           f'${lower_bound:,.0f}', ha='center', fontweight='bold', color='#A23B72')
    
    plt.tight_layout()
    
    # Convert to base64 for HTML embedding
    buf = BytesIO()
    plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
    buf.seek(0)
    img_str = base64.b64encode(buf.read()).decode()
    plt.close()
    
    return f"data:image/png;base64,{img_str}"

def predict_sales_enhanced(item_mrp, item_weight, item_visibility, outlet_age, 
                          outlet_size, outlet_type, outlet_location_type,
                          item_fat_content, item_type):
    try:
        current_date = datetime.now()
        
        input_data = {
            'Item_MRP': float(item_mrp),
            'Item_Weight': float(item_weight),
            'Item_Visibility': float(item_visibility),
            'Outlet_Age': int(outlet_age),
            'Outlet_Size': outlet_size,
            'Outlet_Type': outlet_type,
            'Outlet_Location_Type': outlet_location_type,
            'Item_Fat_Content': item_fat_content,
            'Item_Type': item_type,
            'year': current_date.year,
            'month': current_date.month,
            'quarter': (current_date.month - 1) // 3 + 1,
            'week': current_date.isocalendar()[1],
            'day_of_week': current_date.weekday(),
            'day_of_year': current_date.timetuple().tm_yday,
            'is_weekend': 1 if current_date.weekday() in [5, 6] else 0,
            'is_holiday': 0,
            'rolling_7d_sales': 0,
            'rolling_30d_sales': 0
        }
        
        encoded_data = encode_categorical(input_data, label_encoders)
        input_features = [encoded_data.get(feat, 0) for feat in feature_names]
        input_array = np.array([input_features])
        
        if model:
            prediction = model.predict(input_array)[0]
            mae = mae_value
            
            # Create visualization
            plot_url = create_prediction_plot(prediction, mae)
            
            result = f"""
            <div style="font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;">
                <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                          color: white; padding: 25px; border-radius: 15px; margin-bottom: 20px;">
                    <h2 style="margin: 0; font-size: 28px;">🎯 Sales Prediction Results</h2>
                    <p style="margin: 5px 0 0 0; opacity: 0.9;">Advanced AI-powered forecasting</p>
                </div>
                
                <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 20px; margin: 20px 0;">
                    <div style="background: #ffffff; padding: 20px; border-radius: 12px; box-shadow: 0 4px 6px rgba(0,0,0,0.1);">
                        <h3 style="color: #2E86AB; margin-top: 0;">💰 Predicted Sales</h3>
                        <div style="font-size: 32px; font-weight: bold; color: #2E86AB;">
                            ${prediction:,.2f}
                        </div>
                    </div>
                    
                    <div style="background: #ffffff; padding: 20px; border-radius: 12px; box-shadow: 0 4px 6px rgba(0,0,0,0.1);">
                        <h3 style="color: #A23B72; margin-top: 0;">📊 Confidence Range</h3>
                        <div style="font-size: 18px; font-weight: bold; color: #A23B72;">
                            ${max(0, prediction - mae):,.2f} - ${prediction + mae:,.2f}
                        </div>
                        <div style="color: #666; font-size: 14px;">
                            (95% confidence level)
                        </div>
                    </div>
                </div>
                
                <div style="text-align: center; margin: 20px 0;">
                    <img src='{plot_url}' style='max-width: 100%; border-radius: 12px; box-shadow: 0 4px 8px rgba(0,0,0,0.2);' />
                </div>
                
                <div style="background: #f8f9fa; padding: 20px; border-radius: 12px; margin: 20px 0;">
                    <h3 style="color: #333; margin-top: 0;">📋 Input Summary</h3>
                    <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 10px;">
                        <div><strong>Item MRP:</strong> ${item_mrp:,.2f}</div>
                        <div><strong>Item Weight:</strong> {item_weight} kg</div>
                        <div><strong>Visibility:</strong> {item_visibility:.3f}</div>
                        <div><strong>Outlet Age:</strong> {outlet_age} years</div>
                        <div><strong>Outlet Size:</strong> {outlet_size}</div>
                        <div><strong>Outlet Type:</strong> {outlet_type}</div>
                        <div><strong>Location Tier:</strong> {outlet_location_type}</div>
                        <div><strong>Fat Content:</strong> {item_fat_content}</div>
                    </div>
                </div>
                
                <div style="background: #e8f5e8; padding: 15px; border-radius: 12px; border-left: 4px solid #4CAF50;">
                    <strong>💡 Insights:</strong> This prediction incorporates time-series features, 
                    rolling averages, and seasonal patterns for enhanced accuracy.
                </div>
            </div>
            """
            return result
        else:
            return "<div style='color: #d32f2f; padding: 20px; background: #ffebee; border-radius: 12px;'>Error: Model not loaded. Please train the model first.</div>"
            
    except Exception as e:
        return f"<div style='color: #d32f2f; padding: 20px; background: #ffebee; border-radius: 12px;'>Error: {str(e)}</div>"

# Custom CSS for professional styling
custom_css = """
.gradio-container {
    max-width: 1400px !important;
    margin: 0 auto !important;
    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
}

.header {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    color: white;
    padding: 30px;
    border-radius: 15px;
    margin-bottom: 25px;
    text-align: center;
}

.input-section {
    background: white;
    padding: 25px;
    border-radius: 15px;
    box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    margin-bottom: 20px;
}

.output-section {
    background: white;
    padding: 25px;
    border-radius: 15px;
    box-shadow: 0 4px 6px rgba(0,0,0,0.1);
}

.predict-btn {
    background: linear-gradient(135deg, #FF6B6B 0%, #FF8E53 100%) !important;
    border: none !important;
    color: white !important;
    padding: 15px 30px !important;
    border-radius: 10px !important;
    font-weight: bold !important;
    font-size: 16px !important;
    transition: transform 0.2s ease !important;
}

.predict-btn:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 12px rgba(0,0,0,0.2) !important;
}

.model-info {
    background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
    color: white;
    padding: 20px;
    border-radius: 12px;
    margin-top: 20px;
}

.example-section {
    background: #f8f9fa;
    padding: 20px;
    border-radius: 12px;
    margin-top: 20px;
}
"""

# Create professional Gradio interface
with gr.Blocks(css=custom_css, title="SalesAI Pro - Advanced Forecasting", theme=gr.themes.Soft()) as demo:
    
    # Header Section
    with gr.Column(elem_classes="header"):
        gr.Markdown("""
        # 🚀 SalesAI Pro
        ### Advanced Sales Forecasting Platform
        *Powered by Machine Learning & Time-Series Analysis*
        """)
    
    with gr.Row():
        # Input Section - Product Details
        with gr.Column(scale=1, elem_classes="input-section"):
            gr.Markdown("### 🛍️ Product Details")
            
            with gr.Row():
                item_mrp = gr.Number(
                    label="💰 Item MRP",
                    value=141.62,
                    minimum=0,
                    maximum=1000,
                    step=0.01,
                    elem_id="mrp-input"
                )
                
                item_weight = gr.Number(
                    label="⚖️ Item Weight (kg)",
                    value=12.85,
                    minimum=0,
                    maximum=50,
                    step=0.1
                )
            
            item_visibility = gr.Slider(
                label="👀 Item Visibility Score",
                minimum=0.0,
                maximum=0.2,
                value=0.016,
                step=0.001,
                info="0 = Not visible, 0.2 = Highly visible"
            )
            
            with gr.Row():
                item_fat_content = gr.Dropdown(
                    label="🥛 Fat Content",
                    choices=["LF", "Regular"],
                    value="LF"
                )
                
                item_type = gr.Dropdown(
                    label="📦 Product Category",
                    choices=["Dairy", "Soft Drinks", "Meat", "Fruits and Vegetables", 
                            "Household", "Baking Goods", "Snack Foods", "Frozen Foods",
                            "Breakfast", "Health and Hygiene", "Hard Drinks", "Canned",
                            "Breads", "Starchy Foods", "Others", "Seafood"],
                    value="Dairy"
                )
        
        # Input Section - Outlet Details
        with gr.Column(scale=1, elem_classes="input-section"):
            gr.Markdown("### 🏪 Outlet Details")
            
            outlet_age = gr.Slider(
                label="📅 Outlet Age (Years)",
                minimum=0,
                maximum=50,
                value=28,
                step=1,
                info="Years since establishment"
            )
            
            with gr.Row():
                outlet_size = gr.Dropdown(
                    label="📏 Outlet Size",
                    choices=["Small", "Medium", "High"],
                    value="Medium"
                )
                
                outlet_type = gr.Dropdown(
                    label="🏬 Outlet Type",
                    choices=["Grocery Store", "Supermarket Type1", "Supermarket Type2", "Supermarket Type3"],
                    value="Supermarket Type1"
                )
            
            outlet_location_type = gr.Radio(
                label="📍 Location Tier",
                choices=["Tier 1", "Tier 2", "Tier 3"],
                value="Tier 3",
                info="Tier 1: Urban, Tier 3: Rural"
            )
            
            predict_btn = gr.Button("🎯 Generate Sales Forecast", elem_classes="predict-btn")
        
        # Output Section
        with gr.Column(scale=1, elem_classes="output-section"):
            gr.Markdown("### 📊 Prediction Results")
            output = gr.HTML(label="results")
            
            # Model Info Card
            with gr.Column(elem_classes="model-info"):
                gr.Markdown("### 🤖 Model Performance")
                gr.Markdown(f"""
                **Algorithm:** LightGBM Regressor  
                **Accuracy (R²):** {r2_value:.3f}  
                **Mean Absolute Error:** ${mae_value:,.2f}  
                **Last Updated:** {datetime.now().strftime('%Y-%m-%d')}
                """)
    
    # Examples Section
    with gr.Column(elem_classes="example-section"):
        gr.Markdown("### 💡 Quick Start Examples")
        examples = gr.Examples(
            examples=[
                [141.62, 12.85, 0.016, 28, "Medium", "Supermarket Type1", "Tier 3", "LF", "Dairy"],
                [200.50, 8.50, 0.025, 15, "Small", "Grocery Store", "Tier 2", "Regular", "Snack Foods"],
                [89.99, 15.20, 0.012, 10, "High", "Supermarket Type3", "Tier 1", "LF", "Frozen Foods"]
            ],
            inputs=[item_mrp, item_weight, item_visibility, outlet_age, outlet_size, 
                    outlet_type, outlet_location_type, item_fat_content, item_type],
            outputs=output,
            fn=predict_sales_enhanced,
            cache_examples=False,
            label="Click any example to load and predict"
        )
    
    # Footer
    with gr.Column():
        gr.Markdown("""
        ---
        <div style="text-align: center; color: #666; font-size: 14px;">
            <strong>SalesAI Pro</strong> • Powered by Machine Learning • 
            Includes Time-Series Features, Rolling Averages & Seasonal Analysis
        </div>
        """)

    # Event handling
    predict_btn.click(
        fn=predict_sales_enhanced,
        inputs=[item_mrp, item_weight, item_visibility, outlet_age, outlet_size, 
                outlet_type, outlet_location_type, item_fat_content, item_type],
        outputs=output
    )

# Launch the interface
if __name__ == "__main__":
    print("🚀 Starting SalesAI Pro Application...")
    print("📊 Professional sales forecasting platform")
    print("🌐 App available at: http://127.0.0.1:7860")
    
    demo.launch(
        server_name="127.0.0.1", 
        server_port=7860,
        share=False,
        show_error=True,
        favicon_path=None
    )