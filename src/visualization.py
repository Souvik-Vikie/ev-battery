import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np

def create_voltage_current_plot(df: pd.DataFrame, cycle_number: int) -> go.Figure:
    """
    Create a plot showing voltage and current profiles for a specific cycle.
    """
    fig = go.Figure()
    
    # Add voltage trace
    fig.add_trace(go.Scatter(
        x=df.index,
        y=df['voltage'],
        name='Voltage',
        yaxis='y1'
    ))
    
    # Add current trace
    fig.add_trace(go.Scatter(
        x=df.index,
        y=df['current'],
        name='Current',
        yaxis='y2'
    ))
    
    fig.update_layout(
        title=f'Voltage and Current Profiles - Cycle {cycle_number}',
        yaxis=dict(title='Voltage (V)'),
        yaxis2=dict(title='Current (A)', overlaying='y', side='right')
    )
    
    return fig

def create_capacity_fade_plot(df: pd.DataFrame) -> go.Figure:
    """
    Create a plot showing capacity fade over cycles.
    """
    fig = px.line(df, x='cycle', y='capacity',
                  title='Battery Capacity Fade Over Cycles',
                  labels={'cycle': 'Cycle Number', 'capacity': 'Capacity (Ah)'})
    return fig

def create_feature_importance_plot(importance_df: pd.DataFrame) -> go.Figure:
    """
    Create a bar plot of feature importance.
    """
    fig = go.Figure()
    
    # Add bars for RF importance
    fig.add_trace(go.Bar(
        x=importance_df['feature'],
        y=importance_df['importance_rf'],
        name='Random Forest'
    ))
    
    # Add bars for XGB importance
    fig.add_trace(go.Bar(
        x=importance_df['feature'],
        y=importance_df['importance_xgb'],
        name='XGBoost'
    ))
    
    fig.update_layout(
        title='Feature Importance from Different Models',
        xaxis_title='Features',
        yaxis_title='Importance Score',
        barmode='group'
    )
    
    return fig

def create_spc_chart(data: pd.Series, control_limits: tuple) -> go.Figure:
    """
    Create a Statistical Process Control chart.
    """
    lcl, ucl = control_limits
    center_line = data.mean()
    
    fig = go.Figure()
    
    # Add data points
    fig.add_trace(go.Scatter(
        y=data,
        mode='lines+markers',
        name='Measurement'
    ))
    
    # Add control limits
    fig.add_hline(y=ucl, line_dash="dash", annotation_text="UCL")
    fig.add_hline(y=lcl, line_dash="dash", annotation_text="LCL")
    fig.add_hline(y=center_line, line_dash="dot", annotation_text="CL")
    
    fig.update_layout(
        title='Statistical Process Control Chart',
        yaxis_title='Value',
        xaxis_title='Sample Number'
    )
    
    return fig
