from flask import Flask, render_template, jsonify, request
from flask_cors import CORS
import simulation_runner
import json
import random

app = Flask(__name__)
CORS(app)

simulation_runner.start_simulation()

# Inventory: product_id -> quantity (for the 4 products)
inventory = {4: 100, 5: 100, 6: 100, 10: 100}   # IDs: 4=headphones, 5=watch, 6=SSD, 10=chair
# Orders: list of order dictionaries
orders = []

# Only 4 products
PRODUCTS = [
    {"id": 4, "name": "Noise Cancelling Headphones", "price": 199.99, "image": "https://images.pexels.com/photos/3394659/pexels-photo-3394659.jpeg?auto=compress&cs=tinysrgb&w=150&h=150&fit=crop"},
    {"id": 5, "name": "Smart Watch", "price": 149.99, "image": "https://images.pexels.com/photos/437037/pexels-photo-437037.jpeg?auto=compress&cs=tinysrgb&w=150&h=150&fit=crop"},
    {"id": 6, "name": "Portable SSD 1TB", "price": 119.99, "image": "https://images.pexels.com/photos/2582928/pexels-photo-2582928.jpeg?auto=compress&cs=tinysrgb&w=150&h=150&fit=crop"},
    {"id": 10, "name": "Gaming Chair", "price": 299.99, "image": "https://images.pexels.com/photos/2762247/pexels-photo-2762247.jpeg?auto=compress&cs=tinysrgb&w=150&h=150&fit=crop"}
]

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/festive-sale')
def festive_sale():
    return render_template('festive_sale.html', products=PRODUCTS)

@app.route('/api/add_to_cart/<int:product_id>', methods=['POST'])
def add_to_cart(product_id):
    if product_id not in inventory:
        return jsonify({'error': 'Product not found'}), 404
    if inventory[product_id] <= 0:
        return jsonify({'error': 'Out of stock'}), 400

    inventory[product_id] -= 1

    order = {
        'order_id': len(orders) + 1,
        'product_id': product_id,
        'quantity': 1,
        'status': 'pending'
    }
    orders.append(order)

    simulation_runner.add_user_request('order')

    return jsonify({
        'status': 'success',
        'message': f'Order #{order["order_id"]} placed for product {product_id}. Inventory left: {inventory[product_id]}',
        'order_id': order['order_id']
    })

@app.route('/api/pay/<int:product_id>', methods=['POST'])
def pay(product_id):
    simulation_runner.add_user_request('payment')
    return jsonify({'status': 'success', 'message': f'Payment for product {product_id} processed'})

@app.route('/api/search', methods=['GET'])
def search():
    simulation_runner.add_user_request('search')
    return jsonify({'status': 'success', 'message': 'Search request sent'})

@app.route('/api/bulk_orders', methods=['POST'])
def bulk_orders():
    data = request.get_json()
    count = data.get('count', 100)
    product_ids = [4,5,6,10]  # only the 4 products
    for _ in range(count):
        product_id = random.choice(product_ids)
        if inventory[product_id] > 0:
            inventory[product_id] -= 1
            orders.append({'order_id': len(orders)+1, 'product_id': product_id, 'quantity': 1, 'status': 'pending'})
            simulation_runner.add_user_request('order')
            simulation_runner.add_user_request('payment')
    return jsonify({'status': 'success', 'message': f'{count} orders and payments simulated'})

@app.route('/api/fail/<service>')
def fail_service(service):
    if service in ['order', 'payment', 'search']:
        success = simulation_runner.fail_instance(service)
        if success:
            return jsonify({'status': 'instance failed', 'service': service})
        else:
            return jsonify({'status': 'no active instance to fail'}), 400
    return jsonify({'error': 'invalid service'}), 400

@app.route('/api/metrics')
def metrics():
    return jsonify(simulation_runner.get_latest_metrics())

@app.route('/api/qtable')
def qtable():
    return jsonify(simulation_runner.get_q_table())

@app.route('/api/inventory')
def get_inventory():
    return jsonify(inventory)

if __name__ == '__main__':
    app.run(debug=False, host='0.0.0.0', port=5000, threaded=True, use_reloader=False)