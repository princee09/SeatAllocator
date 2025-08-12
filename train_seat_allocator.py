import pandas as pd
import random
from datetime import datetime
import os

class TrainSeatAllocator:

    def __init__(self):
        self.berth_types = {
            'Lower': 18,
            'Middle': 18,
            'Upper': 18,
            'Side Lower': 9,
            'Side Upper': 9
        }
        
        self.allocated_seats = {berth: 0 for berth in self.berth_types}
        
        self.csv_file = 'train_bookings.csv'
        
        self.initialize_csv()
    
    def initialize_csv(self):
        if not os.path.exists(self.csv_file):
            df = pd.DataFrame(columns=[
                'Passenger_Name', 'Age', 'Gender', 'PWD_Status', 
                'Berth_Allocated', 'Booking_Time', 'Seat_Number'
            ])
            df.to_csv(self.csv_file, index=False)
    
    def get_berth_preference(self, age, gender, pwd_status):
        preferences = []
        
        if age >= 60 or pwd_status.lower() == 'yes':
            preferences = ['Lower', 'Side Lower', 'Middle', 'Upper', 'Side Upper']
        
        elif gender.lower() == 'female':
            preferences = ['Lower', 'Side Lower', 'Middle', 'Side Upper', 'Upper']
        
        else:
            preferences = ['Middle', 'Upper', 'Lower', 'Side Upper', 'Side Lower']
        
        return preferences
    
    def allocate_seat(self, name, age, gender, pwd_status):
        
        if age < 5:
            return {
                'status': 'success',
                'message': 'Child travels with guardian - no separate seat allocated',
                'berth': 'With Guardian',
                'seat_number': 'N/A'
            }
        
        preferences = self.get_berth_preference(age, gender, pwd_status)
        
        for berth_type in preferences:
            if self.allocated_seats[berth_type] < self.berth_types[berth_type]:
                self.allocated_seats[berth_type] += 1
                seat_number = f"{berth_type[0]}{self.allocated_seats[berth_type]:02d}"
                
                self.save_booking(name, age, gender, pwd_status, berth_type, seat_number)
                
                return {
                    'status': 'success',
                    'message': f'Seat allocated successfully',
                    'berth': berth_type,
                    'seat_number': seat_number
                }
        
        return {
            'status': 'failed',
            'message': 'No seats available',
            'berth': None,
            'seat_number': None
        }
    
    def save_booking(self, name, age, gender, pwd_status, berth, seat_number):
        booking_data = {
            'Passenger_Name': name,
            'Age': age,
            'Gender': gender,
            'PWD_Status': pwd_status,
            'Berth_Allocated': berth,
            'Booking_Time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'Seat_Number': seat_number
        }
        
        df = pd.read_csv(self.csv_file)
        
        new_row = pd.DataFrame([booking_data])
        df = pd.concat([df, new_row], ignore_index=True)
        
        df.to_csv(self.csv_file, index=False)
    
    def get_availability_status(self):
        status = {}
        for berth_type, total in self.berth_types.items():
            allocated = self.allocated_seats[berth_type]
            available = total - allocated
            status[berth_type] = {
                'Total': total,
                'Allocated': allocated,
                'Available': available
            }
        return status
    
    def display_bookings(self):
        try:
            df = pd.read_csv(self.csv_file)
            return df
        except FileNotFoundError:
            return pd.DataFrame()

def main():
    allocator = TrainSeatAllocator()
    print("Train Seat Allocation System Initialized!\n")
    
    while True:
        print("\n=== NEW BOOKING ===")
        name = input("Enter passenger name (or type 'exit' to quit): ")
        if name.strip().lower() == 'exit':
            break
        try:
            age = int(input("Enter age: "))
        except ValueError:
            print("Invalid age. Please enter a number.")
            continue
        gender = input("Enter gender (Male/Female): ")
        pwd = input("PWD status (Yes/No): ")
        
        result = allocator.allocate_seat(name, age, gender, pwd)
        print(f"\nBooking Result: {result['message']}")
        if result['berth']:
            print(f"Allocated Berth: {result['berth']}")
            print(f"Seat Number: {result['seat_number']}")
        print("-" * 50)
        
        show_more = input("Show all bookings so far? (y/n): ")
        if show_more.strip().lower() == 'y':
            bookings_df = allocator.display_bookings()
            if not bookings_df.empty:
                print(bookings_df.to_string(index=False))
            else:
                print("No bookings found.")
    
    print("\n=== FINAL SEAT AVAILABILITY ===")
    availability = allocator.get_availability_status()
    for berth, details in availability.items():
        print(f"{berth}: {details['Available']}/{details['Total']} available")

if __name__ == "__main__":
    main()