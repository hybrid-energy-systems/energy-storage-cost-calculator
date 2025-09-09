import dash
from dash import Dash, dcc, html, dash_table, Input, Output, State, callback
import datetime
from dash.dependencies import Input, Output, State
import analyzer.LCOH_calculator as lcoh
from loader.loader import *
import base64
import io
from analyzer.calculator import *
import analyzer.lcoe_calculator as lcoe
import plotly.graph_objects as go
import numpy as np

def dashboard():
    # Initialize the Dash app
    app = dash.Dash(__name__, suppress_callback_exceptions=True)

    # App layout
    app.layout = html.Div([
        html.Div([
            dcc.Dropdown(
            id='page-dropdown',
            options=[
                {'label': 'LCOH Calculation', 'value': 'LCOH'},
                {'label': 'LCOE Calculation', 'value': 'LCOE'},
                {'label': 'Page X3', 'value': 'X3'},
                {'label': 'Page X4', 'value': 'X4'},
            ],
            value='LCOH',  # Default value
            clearable=False
        ), 
        ], style={'margin': '10px'}),
        html.Div(id='page-content')  # Placeholder for page content
    ], style={'backgroundColor': 'white', 'height': '120vh', 'padding': '20px'})

    # Callback to update page content based on dropdown selection
    @app.callback(
        Output('page-content', 'children'),
        [Input('page-dropdown', 'value')]
    )
    def display_page(selected_page):
        if selected_page == 'LCOH':
            # Return layout for LCOH
            return html.Div([
                #html.H3('LCOH Calculation:'),
                html.Div(style={'display': 'flex'}),  # Use flexbox for layout
                html.Div([
                    html.Div([
                        html.Div([ html.Label('Intstalled power:', style={'width': '200px', 'margin-right': '10px'}), dcc.Input(id='input-1', type='number', value=20000)], style={'display': 'flex', 'align-items': 'center', 'margin-bottom': '10px'}),
                        html.Div([ html.Label('CAPEX:', style={'width': '200px', 'margin-right': '10px'}), dcc.Input(id='input-2', type='number', value=1666)], style={'display': 'flex', 'align-items': 'center', 'margin-bottom': '10px'}),
                        html.Div([ html.Label('Energy Consumption:', style={'width': '200px','margin-right': '10px'}), dcc.Input(id='input-3', type='number', value=52.40)], style={'display': 'flex', 'align-items': 'center', 'margin-bottom': '10px'}),
                        html.Div([ html.Label('Stack durability:', style={'width': '200px', 'margin-right': '10px'}), dcc.Input(id='input-4', type='number', value=80000)], style={'display': 'flex', 'align-items': 'center', 'margin-bottom': '10px'}),
                        html.Div([ html.Label('Stack degredation:', style={'width': '200px', 'margin-right': '10px'}), dcc.Input(id='input-5', type='number', value=0.0012)], style={'display': 'flex', 'align-items': 'center', 'margin-bottom': '10px'}),
                        html.Div([ html.Label('Stack replacement costs:', style={'width': '200px', 'margin-right': '10px'}), dcc.Input(id='input-6', type='number', value=0.15)], style={'display': 'flex', 'align-items': 'center', 'margin-bottom': '10px'}),
                        html.Div([ html.Label('Other OPEX:', style={'width': '200px', 'margin-right': '10px'}), dcc.Input(id='input-7', type='number', value=0.02)], style={'display': 'flex', 'align-items': 'center', 'margin-bottom': '10px'}),
                        html.Div([ html.Label('Operating Hours', style={'width': '200px', 'margin-right': '10px'}), dcc.Input(id='input-8', type='number', value=4000)], style={'display': 'flex', 'align-items': 'center', 'margin-bottom': '10px'}),
                        html.Div([ html.Label('Average electricity costs:', style={'width': '200px', 'margin-right': '10px'}), dcc.Input(id='input-9', type='number', value=57.78)], style={'display': 'flex', 'align-items': 'center', 'margin-bottom': '10px'}),
                        html.Div([ html.Label('Grid fees:', style={'width': '200px','margin-right': '10px'}), dcc.Input(id='input-10', type='number', value=26.7)], style={'display': 'flex', 'align-items': 'center', 'margin-bottom': '10px'}),
                        html.Div([ html.Label('Electricity taxes:', style={'width': '200px','margin-right': '10px'}), dcc.Input(id='input-11', type='number', value=33)], style={'display': 'flex', 'align-items': 'center', 'margin-bottom': '10px'}),
                        html.Div([ html.Label('Electrolyser CAPEX subsity', style={'width': '200px', 'margin-right': '10px'}), dcc.Input(id='input-12', type='number', value=0)], style={'display': 'flex', 'align-items': 'center', 'margin-bottom': '10px'}),
                        html.Div([ html.Label('Hydrogen feed-in tariff or green premium:', style={'width': '200px', 'margin-right': '10px'}), dcc.Input(id='input-13', type='number', value=0)], style={'display': 'flex', 'align-items': 'center', 'margin-bottom': '10px'}),
                        html.Div([ html.Label('Reduction of grid fees or electricity taxes:', style={'width': '200px', 'margin-right': '10px'}), dcc.Input(id='input-14', type='number', value=0)], style={'display': 'flex', 'align-items': 'center', 'margin-bottom': '10px'}),
                        html.Div([ html.Label('Oxygen sale prices:', style={'width': '200px', 'margin-right': '10px'}), dcc.Input(id='input-15', type='number', value=0)], style={'display': 'flex', 'align-items': 'center', 'margin-bottom': '10px'}),
                    ]),
                    html.Div(id='result', style={'margin-top': '20px'}),  # Div to display the result
                ], style={'flex': '1'}),
                dcc.Graph(id='input-graph', style={'flex': '2'})  # Right side for graph
            ], style={'display': 'flex', 'align-items': 'flex-start'})
        elif selected_page == 'LCOE':
            return html.Div([
                dcc.Upload(
                    id='upload-data',
                    children=html.Div([
                        'Drag and Drop or ',
                        html.A('Select a CSV or Excel File')
                    ]),
                    style={
                        'width': '100%',
                        'height': '60px',
                        'lineHeight': '60px',
                        'borderWidth': '1px',
                        'borderStyle': 'dashed',
                        'borderRadius': '5px',
                        'textAlign': 'center',
                        'margin': '10px'
                    },
                    # Allow only one file to be uploaded
                    multiple=False
                ),
                html.Div(id='upload-confirmation'),
                dcc.Dropdown(id='sheet-dropdown', placeholder='Select a sheet (if Excel)'),
                html.Div(id='LCOE-result', style={'margin-top': '20px'}),  # Div to display the result
                html.Div(id='output-data-upload'),
            ])
        elif selected_page == 'X3':
            return html.H3('Here is Page X3')
        elif selected_page == 'X4':
            return html.H3('You are viewing Page X4')

    # Callback for Page LCOH
    @app.callback(
        [Output('result', 'children'),
        Output('input-graph', 'figure')],
        [Input(f'input-{i}', 'value') for i in range(1, 16)]
    )
    def update_output_and_graph(*values):
        figure = go.Figure()
        figure = lcoh.waterfall(*values)
        levelized_cost_of_hydrogen = lcoh.LCOH_calculation(*values)
        result = html.H4(f"The LCOH is {levelized_cost_of_hydrogen}.")
        return result, figure

    # Helper function to parse the uploaded content and extract sheet names if Excel
    def parse_excel(contents, filename):
        content_type, content_string = contents.split(',')
        decoded = base64.b64decode(content_string)
        
        try:
            if 'xls' in filename:
                # Parse Excel file and get the sheet names
                excel_file = pd.ExcelFile(io.BytesIO(decoded))
                sheet_names = excel_file.sheet_names  # Get all sheet names
                return sheet_names
            else:
                return None
        except Exception as e:
            print(e)
            return None

    # Callback to handle file upload and display confirmation and contents
    @app.callback(
        [Output('upload-confirmation', 'children'),
        Output('sheet-dropdown', 'options')],
        [Input('upload-data', 'contents')],
        [State('upload-data', 'filename'), State('upload-data', 'last_modified')]
    )
    def update_output(contents, filename, last_modified):
        if contents is not None:
            # Get the sheet names if the file is Excel
            sheet_names = parse_excel(contents, filename)
            
            if sheet_names is not None:
                # Create dropdown options for the sheet names
                sheet_options = [{'label': sheet, 'value': sheet} for sheet in sheet_names]

                # Display file name and upload confirmation
                return (
                    html.Div([
                        html.H5(f'File "{filename}" uploaded successfully.')
                    ]),
                    sheet_options  # Populate the dropdown with sheet names
                )
            else:
                # If it's not an Excel file, show a confirmation without sheet names
                return (
                    html.Div([
                        html.H5(f'File "{filename}" uploaded successfully.'),
                        html.H6(f'Last modified: {last_modified}')
                    ]),
                    []  # No sheet names for non-Excel files
                )
        else:
            return html.Div(['No file uploaded yet.']), []

    # Callback to display the selected sheet content
    @app.callback(
        Output('output-data-upload', 'children'),
        [Input('sheet-dropdown', 'value')],
        [State('upload-data', 'contents'), State('upload-data', 'filename')]
    )
    def display_sheet_content(sheet_name, contents, filename):
        if sheet_name and contents:
            content_type, content_string = contents.split(',')
            decoded = base64.b64decode(content_string)
            try:
                if 'xls' in filename:
                    # Load the selected sheet
                    df = pd.read_excel(io.BytesIO(decoded), sheet_name=sheet_name)
                    df = lcoe.clean_energy_storage_sheet(df, 11, 47) # ToDo Make values changeable
                    LCOE = calculate_LCOE(df, 2020, "ctrl", 0.05)
                    return html.Div([
                        f'Sheet: {sheet_name}',
                        html.H4(f'LCOE Value: {LCOE}'),
                        dash_table.DataTable(
                            data=df.to_dict('records'),
                            columns=[{'name': col, 'id': col} for col in df.columns],
                            style_table={'overflowX': 'auto'},
                            style_cell={
                                'height': 'auto',
                                'minWidth': '150px', 'width': '150px', 'maxWidth': '150px',
                                'whiteSpace': 'normal'
                            },
                            page_size=10,  # Display 10 rows per page
                            sort_action='native',
                            filter_action='native'
                        )
                ])
            except Exception as e:
                return html.Div([f'Error reading sheet "{sheet_name}": {str(e)}'])

        return html.Div(['No sheet selected yet.'])

    return app
